/// ChatGPT
/// Generative AI (GenAI)
/// StepGPT
/// StepGPT
/// StepGPT
/// Generative AI (GenAI)
/// Generative AI (GenAI)
/// SLM Small Language Model
/// DSAI Damn Small AI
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
    write music \
    Hi! I'm StepGPT, created by Stephen Blum. Ask me anything. \
    The quick brown fox jumps over the lazy dog \
    Quick overview of what you are doingi \
    YLang is a statically typed programming language designed with simplicity and readability in mind. It uses explicit type declarations, C as its primary compilation backend, and supports compilation through GCC and Clang. Its syntax aims to be clean and beginner-friendly while providing low-level capabilities. YLang uses familiar constructs such as let, typed variables, functions, arrays, and control-flow statements. The language prioritizes readability without adopting object-oriented programming as its foundation. \
    ".to_string()
}

//"muthuvels" -> [1,3,5,7,3,2,6,7]
struct Tokenizer {
    encoder: HashMap<char, usize>, // <- Enocder
    decoder: Vec<char>,            // <- Decoder
    device: Device,
    length: usize,
}

impl Tokenizer {
    fn new(data: &str, device: Device) -> Self {
        let mut encoder: HashMap<char, usize> = HashMap::new();
        let mut decoder: Vec<char> = Vec::new();
        let mut chars: Vec<char> = data.chars().collect();

        chars.sort();
        chars.dedup();

        let length = chars.len();

        for (index, letter) in chars.iter().enumerate() {
            encoder.insert(*letter, index);
            decoder.push(*letter);
            //println!("{index}:{letter}");
        }

        Self {
            encoder,
            decoder,
            device,
            length,
        }
    }

    fn len(&self) -> usize {
        self.length
    }

    fn encode_batch(&self, input: &str, context: usize) -> Result<(Tensor, Tensor)> {
        let batches: usize = input.len() - context;
        let tokens: Vec<u32> = input.chars().map(|c| self.encoder.get(&c).copied().unwrap_or(0) as u32).collect();

        let features: Vec<u32> = (0..batches).flat_map(|b| tokens[b..b + context].to_vec()).collect();
        let labels: Vec<u32> = (0..batches).map(|b|tokens[b + context]).collect();

        println!("batches {:?}", batches);
        println!("context {:?}", context);
        println!("{:?}", features.len());
        println!("{:?}", labels.len());

        //let x = Tensor::from_vec(vec![1], 1, &self.device)?; 
        //let y = Tensor::from_vec(vec![1], 1, &self.device)?; 

        let length = tokens.len() - context;
        let x = Tensor::from_vec(features.clone(), (batches, context), &self.device)?;
        let y = Tensor::from_vec(labels, length, &self.device)?;

        Ok((x, y))
    }

    fn encode(&self, input: &str) -> Result<Tensor> {
        let tokens: Vec<u32> = input.chars().map(|c| self.encoder.get(&c).copied().unwrap_or(0) as u32).collect();
        let length = tokens.len();
        let tensor = Tensor::from_vec(tokens, (1, length), &self.device)?;

        Ok(tensor)
    }

    // TODO when we can test it.
    fn decode(&self, input: &Tensor) -> Result<String> {
        let token_ids: Vec<u32> = input.argmax(1)?.to_vec1::<u32>()?;
        let letters: Vec<char> = token_ids.iter().map(|id| self.decoder[*id as usize]).collect();
        let result: String = letters.iter().collect();
        Ok(result)
    }
}

struct Model {
    model: Sequential,
    //optimizer: AdamW,
    //varmap: VarMap,
    //varbuilder: VarBuilder,
    tokenizer: Tokenizer,
    learning_rate: f64,
}

impl Model {
    fn init(data: &str, varmap: VarMap, varbuilder: VarBuilder, device: Device) -> Result<Self> {
        let learning_rate: f64 = 0.01;
        let tokenizer: Tokenizer = Tokenizer::new(data, device);

        // METAL - MPS - Mac
        let model: Sequential = seq()
            .add(embedding( tokenizer.len(), EMBEDDING, varbuilder.pp("embedding"))?)
            .add_fn(|p| p.flatten_from(1))
            .add(linear(CONTEXT * EMBEDDING, 64, varbuilder.pp("linear1"))?)
            .add_fn(|p| p.tanh())
            .add(linear(64, tokenizer.len(), varbuilder.pp("linear2"))?);

        Ok(Self {
            model,
            tokenizer,
            learning_rate,
        })
    }

    fn train(&self, steps: usize, varmap: VarMap, data: &str) -> Result<()> {
        let (features, labels) = self.tokenizer.encode_batch(&data, CONTEXT)?;
        let mut optimizer = AdamW::new_lr(varmap.all_vars(), 0.01)?;
        //let &mut optimizer = self.optimizer.clone();
        for step in 0..steps {
            let output = self.model.forward(&features)?;
            let error = loss::cross_entropy(&output, &labels)?;
            // TODO optimizer working
            optimizer.backward_step(&error)?;
            println!("loss: {}", error);
        }
        //let mut optimizer = AdamW::new_lr(varmap.all_vars(), learning_rate)?;
        Ok(())
    }

    fn forward(&self, data: &str) -> Result<Tensor> {
        let tokens = self.tokenizer.encode(data)?;
        let logits = self.model.forward(&tokens)?;
        Ok(logits)
    }

    fn decode(&self, logits: &Tensor) -> Result<String> {
        self.tokenizer.decode(logits)
    }
}
//fn tokenize(data: &str) -> 

fn main() -> Result<()> {
    println!("Generate Training Data");
    let data: String = training_data();

    println!("Tokenizer Training Data");
    let device = Device::Cpu;
    ///let delvice = Device::metal_if_availble(0);
    //let vm = VarMap::new();
    //let vb = VarBuilder::from_varmap(&vm, DType::F32, &device);
    ////let tokenizer: Tokenizer = Tokenizer::new(&data, device);
    //let tokens = tokenizer.encode("Hello Chat!!!  Selvakani")?;
    let mut varmap = VarMap::new();
    //varmap.load("model.safetensors")?;
    let varbuilder = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    //let &mut optimizer = AdamW::new_lr(varmap.all_vars(), 0.01);
    let model = Model::init(&data, varmap.clone(), varbuilder, device)?;
    let (features, labels) = model.tokenizer.encode_batch(&data, CONTEXT)?;

    let output = model.model.forward(&features)?;
    let logits = model.forward("Quck ")?;
    let letters = model.decode(&logits)?;
    println!("{:?}", letters);
    let letters = model.decode(&output)?;
    println!("{:?}", letters);

    // Train
    println!("Train Model");
    model.train(100, varmap.clone(), &data)?;
    varmap.save("model.safetensors")?;
    let mut output: String = "overv".to_string();
    for step in 0..500 {
        let len = output.len();
        let logits = model.forward(&output[len-5..])?;
        let letters = model.decode(&logits)?;
        let letter: char = letters.chars().next().unwrap();
        output.push(letter);
        print!("{}", letter);
    }

    // TODO Train model.train()
    // TODO Test model

    //println!("{tokens}");
    //println!("Create Model");
    //println!("Test Model");
    Ok(())
}
