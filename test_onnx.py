import onnxruntime as ort
import librosa
import numpy as np

def analyze_audio_onnx(audio_path, model_path="AurisDefence_v2.onnx"):
    audio, sr = librosa.load(audio_path, sr=16000)
    target_samples = 16000 * 4
    if len(audio) > target_samples:
        audio = audio[:target_samples]
    else:
        audio = np.pad(audio, (0, target_samples - len(audio)))
        
    mfccs = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=20)
    
    if mfccs.shape[1] > 100:
        mfccs = mfccs[:, :100]
    else:
        pad_width = 100 - mfccs.shape[1]
        mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
        
    input_tensor = np.expand_dims(mfccs.astype(np.float32), axis=0)

    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    raw_logits = session.run([output_name], {input_name: input_tensor})[0]
    
    ai_probability = float(1 / (1 + np.exp(-raw_logits[0]))) * 100
    human_probability = 100 - ai_probability
    
    classification = "AI DEEPFAKE" if ai_probability >= 50.0 else "BIOLOGICAL HUMAN"
    
    print("\n" + "="*45)
    print(f"File Analyzed:        {audio_path}")
    print(f"System Verdict:       {classification}")
    print(f"AI Probability:       {ai_probability:.2f}%")
    print(f"Human Probability:    {human_probability:.2f}%")
    print("="*45)

analyze_audio_onnx("test_sample.mp3")