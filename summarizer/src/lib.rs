mod bindings {
    wit_bindgen::generate!({
        generate_all,
        async: [
            "export:wasmcloud:wasi3-ai-app/summarizer@0.1.0#summarize",
        ],
    });
}

use bindings::exports::wasmcloud::wasi3_ai_app::summarizer::Guest;
use tokenizers::Tokenizer;
use wit_bindgen::StreamReader;
use candle::quantized::gguf_file;
use candle::utils::{cuda_is_available, metal_is_available};
use candle::{Device, Result, Tensor};
use candle_core as candle;
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::models::quantized_qwen3::ModelWeights as Qwen3;
use tracing::{info};

struct Component;

impl Guest for Component {
    async fn summarize(transcription: String) -> StreamReader<u8> {

        tracing_subscriber::fmt()
            .with_env_filter("info")
            .with_writer(std::io::stderr) // or stdout
            .init();
        
        info!("Summarize transcription backend started");

        info!(
            "avx: {}, neon: {}, simd128: {}, f16c: {}",
            candle::utils::with_avx(),
            candle::utils::with_neon(),
            candle::utils::with_simd128(),
            candle::utils::with_f16c()
        );
        
        let (mut tx, rx) = bindings::wit_stream::new::<u8>();

        wit_bindgen::spawn_local(async move {
            let model_path =
                std::path::PathBuf::from("data/Qwen3-0.6B-Q4_K_M/Qwen3-0.6B-Q4_K_M.gguf");
            let mut file = std::fs::File::open(&model_path).unwrap();
            let start = std::time::Instant::now();

            info!("AI Model: Qwen3-0.6B-Q4_K_M.gguf");
            
            let cpu = true;
            let device = device(cpu).unwrap();
            //let device = Device::new_cuda(0).unwrap();

            let mut model = {
                let model = gguf_file::Content::read(&mut file)
                    .map_err(|e| e.with_path(model_path))
                    .unwrap();
                let mut total_size_in_bytes = 0;
                for (_, tensor) in model.tensor_infos.iter() {
                    let elem_count = tensor.shape.elem_count();
                    total_size_in_bytes +=
                        elem_count * tensor.ggml_dtype.type_size() / tensor.ggml_dtype.block_size();
                }
                info!(
                    "loaded {:?} tensors ({}) in {:.2}s",
                    model.tensor_infos.len(),
                    total_size_in_bytes.to_string(),
                    start.elapsed().as_secs_f32(),
                );
                Qwen3::from_gguf(model, &mut file, &device).unwrap()
            };

            info!("AI Model: Qwen3-0.6B-Q4_K_M.gguf");
            info!("AI Model built");
            
            let tokenizer_path = "data/Qwen3-0.6B-Q4_K_M/tokenizer.json";
            //let tokenizer_path = "data/Qwen3-0.6B-Q4_K_M/Qwen3-0.6B-Q4_K_M.gguf";
            //let tokenizer = Tokenizer::from_gguf_file(tokenizer_path).unwrap();

            let tokenizer = Tokenizer::from_file(tokenizer_path).unwrap();
            let mut tos = TokenOutputStream::new(tokenizer);

            //let transcription = "[Music]Alright, hi Ben. How's it going, John?You know, I haven't talked to you in so long.And it was, but it's fairly like ages since I was last in a headlock by you.I know. Uh, well, or are you still in it?No, no, I definitely at the end of the last episode, right?";
            info!(transcription = transcription,"Transcription received.");
            
            let user_prompt = format!(
                "Summarize the following conversation transcript. Output the summary in this exact format:\n\n\
                 1. A one-line title starting with \"# Title: \".\n\
                 2. A bullet point for each speaker, starting with \"- **[Speaker Name]**: \", followed by a brief summary (1-2 sentences) of what they said.\n\n\
                 Example:\n\
                 Transcript: John: We need to launch the product next week. Sarah: The testing is not complete yet. John: We can do a soft launch.\n\
                 Output:\n\
                 # Title: Product Launch Timeline\n\
                 - **John**: Proposed launching next week and suggested a soft launch as a compromise.\n\
                 - **Sarah**: Expressed concerns about the timeline because testing is incomplete.\n\n\
                 Now summarize this transcript:\n\
                 {}\n\n\
                 Output:",
                transcription
            );
            
            // /no_think
            let system_prompt = format!("<|im_start|>system\n
            You are an AI assistant specialised in summarising audio transcriptions accurately and concisely. /no_think
            <|im_end|>\n"
            );
            
            info!(system_prompt=system_prompt, "AI assistant system prompt.");
            
            let prompt_str = format!(
                "{}<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                system_prompt, user_prompt
            );

            // let prompt_str = DEFAULT_PROMPT.to_string();

            // let prompt_str =
            //     format!("<|im_start|>user\n{prompt_str}<|im_end|>\n<|im_start|>assistant\n");
            

            let tokens = tos.tokenizer().encode(prompt_str, true).unwrap();

            let tokens = tokens.get_ids();

            let sample_len: usize = 1000;
            let to_sample = sample_len.saturating_sub(1);

            let mut all_tokens = vec![];
            let temperature: f64 = 0.6;

            let top_p: Option<f64> = Some(0.95);
            let top_k: Option<usize> = Some(20);
            let seed: u64 = 0;

            let mut logits_processor = {
                let temperature = temperature;
                let sampling = if temperature <= 0. {
                    Sampling::ArgMax
                } else {
                    match (top_k, top_p) {
                        (None, None) => Sampling::All { temperature },
                        (Some(k), None) => Sampling::TopK { k, temperature },
                        (None, Some(p)) => Sampling::TopP { p, temperature },
                        (Some(k), Some(p)) => Sampling::TopKThenTopP { k, p, temperature },
                    }
                };
                LogitsProcessor::from_sampling(seed, sampling)
            };

            //let start_prompt_processing = std::time::Instant::now();
            let split_prompt = false;

            let mut next_token = if !split_prompt {
                let input = Tensor::new(tokens, &device).unwrap().unsqueeze(0).unwrap();
                let logits = model.forward(&input, 0).unwrap();
                let logits = logits.squeeze(0).unwrap();
                logits_processor.sample(&logits).unwrap()
            } else {
                let mut next_token = 0;

                for (pos, token) in tokens.iter().enumerate() {
                    let input = Tensor::new(&[*token], &device)
                        .unwrap()
                        .unsqueeze(0)
                        .unwrap();
                    let logits = model.forward(&input, pos).unwrap();
                    let logits = logits.squeeze(0).unwrap();
                    next_token = logits_processor.sample(&logits).unwrap()
                }
                next_token
            };

            //let prompt_dt = start_prompt_processing.elapsed();

            all_tokens.push(next_token);

            info!("Prompt processing started.");
            
            if let Some(t) = tos.next_token(next_token).unwrap() {

                info!(t);
                
                tx.write_all(t.into_bytes()).await;
            }

            let eos_token = tos.tokenizer().token_to_id("<|im_end|>").unwrap();

            //let start_post_prompt = std::time::Instant::now();
            let repeat_penalty: f32 = 1.5;
            let repeat_last_n: usize = 64;

            //let mut sampled = 0;
            for index in 0..to_sample {
                let input = Tensor::new(&[next_token], &device)
                    .unwrap()
                    .unsqueeze(0)
                    .unwrap();
                let logits = model.forward(&input, tokens.len() + index).unwrap();
                let logits = logits.squeeze(0).unwrap();
                let logits = if repeat_penalty == 1. {
                    logits
                } else {
                    let start_at = all_tokens.len().saturating_sub(repeat_last_n);
                    candle_transformers::utils::apply_repeat_penalty(
                        &logits,
                        repeat_penalty,
                        &all_tokens[start_at..],
                    )
                    .unwrap()
                };
                next_token = logits_processor.sample(&logits).unwrap();
                all_tokens.push(next_token);
                if let Some(t) = tos.next_token(next_token).unwrap() {
                    info!("{t}");
                    //std::io::stdout().flush().unwrap();
                    tx.write_all(t.into_bytes()).await;
                }
                //sampled += 1;

                if next_token == eos_token {
                    break;
                };
            }

            if let Some(rest) = tos.decode_rest().map_err(candle::Error::msg).unwrap() {
                info!("{rest}");

                tx.write_all(rest.into_bytes()).await;
            }
            
            info!("Prompt processing end.");

            info!("Summarize transcription complete.");
            
            info!("*****************************************");
            
            drop(tx);
        });
        rx
    }
}

bindings::export!(Component with_types_in bindings);

/// A streaming token decoder wrapper that yields incremental text as tokens are added.
pub struct TokenOutputStream {
    tokenizer: Tokenizer,
    tokens: Vec<u32>,
    prev_index: usize,
    current_index: usize,
}

impl TokenOutputStream {
    pub fn new(tokenizer: Tokenizer) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            prev_index: 0,
            current_index: 0,
        }
    }

    pub fn into_inner(self) -> Tokenizer {
        self.tokenizer
    }

    /// Decodes a slice of token IDs into a String, skipping special tokens.
    fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(tokens, true) // skip_special_tokens = true
            .map_err(|e| candle::Error::Msg(e.to_string()))
    }

    /// Pushes a new token and returns the newly decoded text fragment (if any).
    pub fn next_token(&mut self, token: u32) -> Result<Option<String>> {
        let prev_text = if self.tokens.is_empty() {
            String::new()
        } else {
            let tokens = &self.tokens[self.prev_index..self.current_index];
            self.decode(tokens)?
        };
        self.tokens.push(token);
        let text = self.decode(&self.tokens[self.prev_index..])?;
        if text.len() > prev_text.len() && text.chars().last().unwrap().is_alphanumeric() {
            let text = text.split_at(prev_text.len());
            self.prev_index = self.current_index;
            self.current_index = self.tokens.len();
            Ok(Some(text.1.to_string()))
        } else {
            Ok(None)
        }
    }

    /// Returns the remaining undecoded text (if any) without consuming the tokens.
    pub fn decode_rest(&self) -> Result<Option<String>> {
        let prev_text = if self.tokens.is_empty() {
            String::new()
        } else {
            let tokens = &self.tokens[self.prev_index..self.current_index];
            self.decode(tokens)?
        };
        let text = self.decode(&self.tokens[self.prev_index..])?;
        if text.len() > prev_text.len() {
            let text = text.split_at(prev_text.len());
            Ok(Some(text.1.to_string()))
        } else {
            Ok(None)
        }
    }

    /// Decodes the entire token buffer into a single String.
    pub fn decode_all(&self) -> Result<String> {
        self.decode(&self.tokens)
    }

    /// Retrieves the token ID for a given token string.
    // pub fn get_token_id(&self, token_s: &str) -> Option<u32> {
    //     let token_id = self.tokenizer.get_token_id(token_s);

    //     token_id
    // }

    /// Returns a reference to the underlying tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Clears the internal token buffer.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.prev_index = 0;
        self.current_index = 0;
    }
}

pub fn device(cpu: bool) -> Result<Device> {
    if cpu {
        Ok(Device::Cpu)
    } else if cuda_is_available() {
        Ok(Device::new_cuda(0)?)
    } else if metal_is_available() {
        Ok(Device::new_metal(0)?)
    } else {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            println!(
                "Running on CPU, to run on GPU(metal), build this example with `--features metal`"
            );
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            println!("Running on CPU, to run on GPU, build this example with `--features cuda`");
        }
        Ok(Device::Cpu)
    }
}
