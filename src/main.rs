/// Generative AI (GenAI)
/// Generative AI (GenAI)
/// Generative AI (GenAI)
/// SLM Small Language Model
/// Char level model
/// N-gram model predicst the next letter
/// Rust Programming Language
/// Huggingface Candle Lib - INSPIRED BY libTORCH
/// 0.001B param model

use candle_core::{Result, DType, Tensor, Device};
use candle_nn::{AdamW, Optimizer, Module, Embedding, Linear, Sequential};
use candle_nn::{seq, embedding, linear, loss};
use candle_nn::{VarBuilder, VarMap};
use std::collections::HashMap;

/*
/// Ideas for DATA
"trading data"
"Finacial Data"
"Dictionary"
"what should our training data be???"
*/

// Hyperparams of Model and Limits
const CONTEXT: usize = 5;
const EMBEDDING: usize = 20;

fn training_data() -> String {
    "functional programming is just so very simple \
    and straightforward, I've just been using it to \
    write music".to_string()
}

//"muthuvels" -> [1,3,5,7,3,2,6,7]
struct Tokenizer {
    encoder: HashMap<char, usize>, // <- Enocder
    decoder: Vec<char>,            // <- Decoder
    device: Device,
}

impl Tokenizer {
    fn new(data: &str, device: Device) -> Self {
        let mut encoder: HashMap<char, usize> = HashMap::new();
        let mut decoder: Vec<char> = Vec::new();
        let mut chars: Vec<char> = data.chars().collect();

        chars.sort();
        chars.dedup();

        for (index, letter) in chars.iter().enumerate() {
            encoder.insert(*letter, index);
            decoder.push(*letter);
            println!("{index}:{letter}");
        }

        Tokenizer {
            encoder,
            decoder,
            device,
        }
    }

    fn encode(&self, input: &str) -> Result<Tensor> {
        let tokens: Vec<f32> = input.chars().map(|c| self.encoder.get(&c).copied().unwrap_or(0) as f32).collect();
        let length = tokens.len();
        let tensor = Tensor::from_vec(tokens, (length,), &self.device)?;

        Ok(tensor)
    }

    // TODO when we can test it.
    fn decode(&self, input: &Tensor) { // -> Result<String> {
        // TODO argmax or temp
        //input.flat_map()
        //Ok(logits)
    }
}

// TODO TOMORROW
struct Model {
    //embedding: Embedding,
    //linear1: Linear,
    //linear2: Linear,
    model: Sequential,
    //optimizer: AdamW,
    tokenizer: Tokenizer,
    learning_rate: f64,
}

impl Model {
    fn init(data: &str, device: Device) -> Result<Self> {
        let learning_rate: f64 = 0.01;
        let varmap = VarMap::new();
        let varbuilder = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let tokenizer: Tokenizer = Tokenizer::new(data, device);
        let mut optimizer = AdamW::new_lr(varmap.all_vars(), learning_rate)?;

        // embeddign
        // linaer
        // activation
        // linear
        // activaiont
        // linear
        let model: Sequential = seq()
            .add(embedding( 10, 10, varbuilder.pp("embedding"))?)
            .add(linear(10,10, varbuilder.pp("linaklsdjflkasd"))?);

        Ok(Self {
            model,
            tokenizer,
            learning_rate,
        })
    }
}

//fn tokenize(data: &str) -> 

fn main() -> Result<()> {
    println!("Generate Training Data");
    let data: String = training_data();
    println!("Tokenizer Training Data");
    let device = Device::Cpu;
    let vm = VarMap::new();
    let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
    ////let tokenizer: Tokenizer = Tokenizer::new(&data, device);
    //let tokens = tokenizer.encode("Hello Chat!!!  Selvakani")?;

    let model = Model::init(&data, device)?;

    //let model = Model {
        
    //};
    //println!("{tokens}");
    println!("Create Model");
    println!("Train Model");
    println!("Test Model");
    Ok(())
}
