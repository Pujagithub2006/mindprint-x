import time
import threading
import logging
import numpy as np

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    import librosa
except ImportError:
    librosa = None

logger = logging.getLogger(__name__)

class VoiceMonitor:
    def __init__(self, sample_rate=16000, duration=3.0, mfcc_features=13):
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_mfcc = mfcc_features
        self.enabled = True
        self.running = False
        self.thread = None
        
        self.latest_mfcc = None
        self.latest_pitch = None
        self.lock = threading.Lock()

    def start(self):
        if sd is None or librosa is None:
            logger.warning("Dependencies missing (sounddevice or librosa). VoiceMonitor offline.")
            return

        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        logger.info("VoiceMonitor thread started (Audio Biometrics Active).")

    def stop(self):
        self.running = False
        self.enabled = False
        if sd is not None:
            sd.stop()

    def toggle_privacy(self) -> bool:
        self.enabled = not self.enabled
        if not self.enabled:
            if sd is not None:
                # Stop any active recording immediately and release hardware
                sd.stop()
            logger.info("Microphone privacy ON (Hardware released).")
        else:
            logger.info("Microphone privacy OFF (Hardware active).")
        return self.enabled

    def _monitor_loop(self):
        """
        Periodically records fixed-length audio snippets and extracts MFCC/Pitch features.
        The default sounddevice.rec opens and closes streams per recording, guaranteeing hardware release.
        """
        while self.running:
            if not self.enabled:
                time.sleep(1.0)
                continue
            
            try:
                # Record synchronous chunk (releases hardware when done)
                frames = int(self.duration * self.sample_rate)
                recording = sd.rec(
                    frames, 
                    samplerate=self.sample_rate, 
                    channels=1, 
                    dtype='float32'
                )
                
                # Block until snippet recording is finished
                sd.wait()
                
                # If privacy toggled ON mid-recording, discard and loop
                if not self.enabled or not self.running:
                    continue
                    
                # Process the audio snippet
                audio_data = recording.flatten()
                
                # Simple Voice Activity Detection (VAD) via RMS energy
                rms_energy = np.sqrt(np.mean(audio_data**2))
                if rms_energy < 0.005:
                    # Too quiet, assuming ambient silence/no active voice
                    time.sleep(2.0)
                    continue
                
                # Extract 1D MFCC (Mel-Frequency Cepstral Coefficients) array
                mfccs = librosa.feature.mfcc(y=audio_data, sr=self.sample_rate, n_mfcc=self.n_mfcc)
                mfcc_mean = np.mean(mfccs, axis=1)
                
                # Basic pitch/tone tracking (Fundamental frequency)
                pitches, magnitudes = librosa.piptrack(y=audio_data, sr=self.sample_rate)
                valid_pitches = pitches[magnitudes > np.percentile(magnitudes, 90)]
                pitch_mean = float(np.mean(valid_pitches)) if valid_pitches.shape[0] > 0 else 0.0
                
                with self.lock:
                    self.latest_mfcc = mfcc_mean.tolist()
                    self.latest_pitch = pitch_mean
                
            except Exception as e:
                logger.error(f"VoiceMonitor hardware/processing error: {e}")
                time.sleep(2.0)
                
            # Inter-record delay to minimize continuous CPU consumption
            time.sleep(1.0)

    def get_current_metrics(self) -> dict:
        """
        Consumed by the daemon loop every 30 seconds to inject into the behavioral SVM.
        """
        if not self.enabled:
            return None
            
        with self.lock:
            if self.latest_mfcc is None:
                return None
                
            metrics = {
                "mfcc_mean": self.latest_mfcc,
                "avg_pitch": self.latest_pitch
            }
            
            # Clear after reading to ensure the monitor supplies fresh data next tick
            self.latest_mfcc = None
            self.latest_pitch = None
            
        return metrics
