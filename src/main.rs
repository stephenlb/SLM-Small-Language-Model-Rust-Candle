/// Generative AI (GenAI)
/// Generative AI (GenAI)
/// Generative AI (GenAI)
/// SLM Small Language Model
/// Char level model
/// N-gram model predicst the next letter
/// Rust Programming Language
/// 0.001B param model

use candle_core::{Result, DType, Tensor, Device};
use candle_nn::{AdamW, Optimizer, Module};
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
    encoder: HashMap<String, usize>, // <- Enocder
    decoder: Vec<usize>,             // <- Decoder
}

impl Tokenizer {
    fn new(data: &str) -> Self {
        let encoder: HashMap<String, usize> = HashMap::new();
        let decoder: Vec<usize> = Vec::new();
        let mut chars: Vec<char> = data.chars().collect();

        chars.sort();
        chars.dedup();

        for (index, letter) in chars.iter().enumerate() {
            println!("{index}:{letter}");
        }

        Tokenizer {
            encoder,
            decoder,
        }
    }

    fn encode(input: &str) -> Result<Tensor> {
    }
    fn decode(input: &Tensor) -> Result<String> {
    }
}

//fn tokenize(data: &str) -> 

fn main() -> Result<()> {
    println!("Generate Training Data");
    let data: String = training_data();
    println!("Tokenizer Training Data");
    let tokenizer: Tokenizer = Tokenizer::new(&data);
    println!("Create Model");
    println!("Train Model");
    println!("Test Model");
    Ok(())
}
