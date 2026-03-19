import torchaudio
import ffmpeg
import tempfile
import os

def prepare_audio_for_model(file_path, target_sr=16000):
    
    # 1. Sistemde geçici bir fiziksel .wav dosyası oluştur (RAM'de değil, diskte)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
        temp_wav_path = temp_wav.name

    try:
        # 2. "pipe:" YERİNE, ffmpeg'e oluşturduğumuz fiziksel dosyaya yazmasını söylüyoruz
        (
            ffmpeg
            .input(file_path)
            .output(temp_wav_path, format="wav", ac=1, ar=target_sr)
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )

        waveform, sample_rate = torchaudio.load(temp_wav_path, backend="soundfile")

        if sample_rate != target_sr:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sr)
            waveform = resampler(waveform)

        return waveform

    except ffmpeg.Error as e:
        raise RuntimeError(f"ffmpeg dönüştürme hatası: {e.stderr.decode()}")
    
    finally:
        # 4. İşlem bitince o geçici WAV dosyasını silip temizlik yapıyoruz
        if os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)