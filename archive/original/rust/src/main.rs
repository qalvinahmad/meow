use anyhow::{Context, Result};
use ndarray::Array2;
use serde::Serialize;
use std::path::Path;
use tensorflow::{Graph, Session, SessionRunner, Tensor};

#[derive(Serialize)]
struct Prediction {
    mood: String,
    confidence: f32,
    possible_moods: Vec<String>,
}

#[derive(Serialize)]
struct PredictionResponse {
    status: String,
    prediction: Option<Prediction>,
    message: Option<String>,
}

struct CatMoodPredictor {
    session: Session,
    graph: Graph,
}

impl CatMoodPredictor {
    pub fn new() -> Result<Self> {
        let mut graph = Graph::new();
        
        // Load saved model
        let model_path = "cat_mood_classifier";
        tensorflow::SavedModelBundle::load(
            &SessionOptions::new(),
            &["serve"],
            &mut graph,
            model_path
        ).context("Failed to load model")?;

        let session = Session::new(&SessionOptions::new(), &graph)?;

        Ok(Self { session, graph })
    }

    pub fn predict_audio(&self, audio_path: &Path) -> Result<PredictionResponse> {
        match self.process_prediction(audio_path) {
            Ok((mood, confidence)) => Ok(PredictionResponse {
                status: "success".to_string(),
                prediction: Some(Prediction {
                    mood,
                    confidence,
                    possible_moods: vec![
                        "Happy".to_string(),
                        "Angry".to_string(),
                        "Sad".to_string(),
                        // Add other moods based on your model
                    ],
                }),
                message: None,
            }),
            Err(e) => Ok(PredictionResponse {
                status: "error".to_string(),
                prediction: None,
                message: Some(e.to_string()),
            }),
        }
    }

    fn process_prediction(&self, audio_path: &Path) -> Result<(String, f32)> {
        // Extract features from audio
        let features = self.extract_features(audio_path)?;
        
        // Create input tensor
        let input_tensor = Tensor::new(&[1, features.len() as u64])
            .with_values(&features)?;

        // Run prediction
        let mut runner = self.session.runner();
        runner.add_feed(&self.graph.operation_by_name_required("input")?, 0, &input_tensor);
        runner.add_fetch(&self.graph.operation_by_name_required("output")?, 0);

        let outputs = runner.run()?;
        let output = outputs[0].clone();
        
        // Process output
        let probabilities: Vec<f32> = output.to_vec()?;
        let (class_idx, confidence) = self.get_max_probability(&probabilities);
        
        Ok((self.class_to_mood(class_idx), confidence * 100.0))
    }

    fn extract_features(&self, audio_path: &Path) -> Result<Vec<f32>> {
        // Implementation for feature extraction
        // This should match your Python implementation
        unimplemented!("Feature extraction not implemented")
    }

    fn get_max_probability(&self, probabilities: &[f32]) -> (usize, f32) {
        probabilities
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, &prob)| (idx, prob))
            .unwrap_or((0, 0.0))
    }

    fn class_to_mood(&self, class_idx: usize) -> String {
        match class_idx {
            0 => "Happy",
            1 => "Angry",
            2 => "Sad",
            // Add other mappings based on your model
            _ => "Unknown",
        }.to_string()
    }
}

fn main() -> Result<()> {
    let predictor = CatMoodPredictor::new()?;
    
    // Example usage
    let audio_path = Path::new("test_audio.wav");
    let result = predictor.predict_audio(&audio_path)?;
    
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
