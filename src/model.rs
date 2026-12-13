use anyhow::{Result, ensure};
use candle_core::{D, DType, Tensor};
use candle_nn::{Embedding, Init, LayerNorm, Linear, Module, VarBuilder, ops};
use serde::{Deserialize, Serialize};

pub const VOCAB: usize = 256;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Config {
    pub context: usize,
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.context > 0, "context must be positive");
        ensure!(
            self.width > 0 && self.heads > 0 && self.width.is_multiple_of(self.heads),
            "width must be positive and divisible by the number of heads"
        );
        ensure!(self.layers > 0, "at least one layer is required");
        let max_elements = isize::MAX as usize / size_of::<f32>();
        ensure!(
            self.context <= max_elements / self.context / self.heads
                && self.context <= max_elements / self.width
                && self.width <= max_elements / self.width / 4 / self.layers,
            "model dimensions exceed addressable tensor sizes"
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Lora {
    pub rank: usize,
    pub alpha: f64,
}

struct Projection {
    base: Linear,
    adapter: Option<(Linear, Linear, f64)>,
}

impl Projection {
    fn new(width: usize, base: VarBuilder, adapter: Option<(VarBuilder, Lora)>) -> Result<Self> {
        let base = candle_nn::linear_no_bias(width, width, base)?;
        let adapter = if let Some((vb, config)) = adapter {
            let a = vb.get_with_hints(
                (config.rank, width),
                "a",
                candle_nn::init::DEFAULT_KAIMING_UNIFORM,
            )?;
            let b = vb.get_with_hints((width, config.rank), "b", Init::Const(0.))?;
            Some((
                Linear::new(a, None),
                Linear::new(b, None),
                config.alpha / config.rank as f64,
            ))
        } else {
            None
        };
        Ok(Self { base, adapter })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let base = self.base.forward(x)?;
        if let Some((a, b, scale)) = &self.adapter {
            return Ok((base + (b.forward(&a.forward(x)?)? * *scale)?)?);
        }
        Ok(base)
    }

    fn merged_weight(&self) -> Result<Tensor> {
        let base = self.base.weight();
        if let Some((a, b, scale)) = &self.adapter {
            return Ok((base + (b.weight().matmul(a.weight())? * *scale)?)?);
        }
        Ok(base.clone())
    }
}

fn normalize(layer: &LayerNorm, input: &Tensor) -> Result<Tensor> {
    // Candle's fused layer normalization does not record a backward operation.
    let bias = layer
        .bias()
        .ok_or_else(|| anyhow::anyhow!("missing layer normalization bias"))?;
    Ok(ops::layer_norm_slow(input, layer.weight(), bias, 1e-5)?)
}

struct Block {
    attention_norm: LayerNorm,
    mlp_norm: LayerNorm,
    query: Projection,
    key: Projection,
    value: Projection,
    output: Projection,
    up: Linear,
    down: Linear,
    heads: usize,
}

impl Block {
    fn new(config: &Config, vb: VarBuilder, lora: Option<(VarBuilder, Lora)>) -> Result<Self> {
        let width = config.width;
        let projection = |name| {
            Projection::new(
                width,
                vb.pp(name),
                lora.as_ref().map(|(vb, config)| (vb.pp(name), *config)),
            )
        };
        Ok(Self {
            attention_norm: candle_nn::layer_norm(width, 1e-5, vb.pp("attention_norm"))?,
            mlp_norm: candle_nn::layer_norm(width, 1e-5, vb.pp("mlp_norm"))?,
            query: projection("query")?,
            key: projection("key")?,
            value: projection("value")?,
            output: projection("output")?,
            up: candle_nn::linear(width, width * 4, vb.pp("up"))?,
            down: candle_nn::linear(width * 4, width, vb.pp("down"))?,
            heads: config.heads,
        })
    }

    fn forward(&self, input: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (batch, length, width) = input.dims3()?;
        let head_width = width / self.heads;
        let normalized = normalize(&self.attention_norm, input)?;
        let project = |projection: &Projection| -> Result<Tensor> {
            Ok(projection
                .forward(&normalized)?
                .reshape((batch, length, self.heads, head_width))?
                .transpose(1, 2)?
                .contiguous()?)
        };
        let query = project(&self.query)?;
        let key = project(&self.key)?;
        let value = project(&self.value)?;
        let scores = (query.matmul(&key.transpose(2, 3)?)? / (head_width as f64).sqrt())?;
        let probabilities = ops::softmax(&scores.broadcast_add(mask)?, D::Minus1)?;
        let attention = probabilities
            .matmul(&value)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, length, width))?;
        let hidden = (input + self.output.forward(&attention)?)?;
        let expanded = self.up.forward(&normalize(&self.mlp_norm, &hidden)?)?;
        Ok((&hidden + self.down.forward(&expanded.gelu_erf()?)?)?)
    }
}

pub struct Model {
    tokens: Embedding,
    positions: Embedding,
    blocks: Vec<Block>,
    norm: LayerNorm,
    head: Linear,
    context: usize,
}

impl Model {
    pub fn new(config: &Config, vb: VarBuilder, lora: Option<(VarBuilder, Lora)>) -> Result<Self> {
        let blocks = (0..config.layers)
            .map(|index| {
                let name = format!("block_{index}");
                Block::new(
                    config,
                    vb.pp(&name),
                    lora.as_ref().map(|(vb, config)| (vb.pp(&name), *config)),
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            tokens: candle_nn::embedding(VOCAB, config.width, vb.pp("tokens"))?,
            positions: candle_nn::embedding(config.context, config.width, vb.pp("positions"))?,
            blocks,
            norm: candle_nn::layer_norm(config.width, 1e-5, vb.pp("norm"))?,
            head: candle_nn::linear_no_bias(config.width, VOCAB, vb.pp("head"))?,
            context: config.context,
        })
    }

    pub fn forward(&self, tokens: &Tensor) -> Result<Tensor> {
        let (_, length) = tokens.dims2()?;
        ensure!(
            length > 0 && length <= self.context,
            "invalid sequence length"
        );
        let device = tokens.device();
        let positions = Tensor::arange(0u32, u32::try_from(length)?, device)?;
        let mut hidden = self
            .tokens
            .forward(tokens)?
            .broadcast_add(&self.positions.forward(&positions)?)?;
        let mask = (0..length)
            .flat_map(|row| {
                (0..length).map(move |col| if col > row { f32::NEG_INFINITY } else { 0. })
            })
            .collect::<Vec<_>>();
        let mask = Tensor::from_vec(mask, (length, length), device)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden, &mask)?;
        }
        Ok(self.head.forward(&normalize(&self.norm, &hidden)?)?)
    }

    pub fn merge_adapters(
        &self,
        weights: &mut std::collections::HashMap<String, Tensor>,
    ) -> Result<()> {
        for (index, block) in self.blocks.iter().enumerate() {
            for (name, projection) in [
                ("query", &block.query),
                ("key", &block.key),
                ("value", &block.value),
                ("output", &block.output),
            ] {
                weights.insert(
                    format!("block_{index}.{name}.weight"),
                    projection.merged_weight()?.detach(),
                );
            }
        }
        Ok(())
    }
}

pub fn loss(model: &Model, input: &Tensor, target: &Tensor) -> Result<Tensor> {
    let logits = model.forward(input)?.reshape(((), VOCAB))?;
    Ok(candle_nn::loss::cross_entropy(
        &logits.to_dtype(DType::F32)?,
        &target.flatten_all()?,
    )?)
}
