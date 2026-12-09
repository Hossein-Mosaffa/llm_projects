# Persian Audio → Meeting Notes

Turns a Persian recording (meeting, lecture, voice note) into clean notes: a summary, key points with timestamps, decisions, action items and open questions, written in English or Persian. It runs as a Google Colab notebook on a free T4 GPU, with a Gradio UI at the end.

<!-- TODO: add a screenshot of the Gradio app and an example of the notes -->

## Pipeline

1. **ffmpeg** converts any audio or video file to 16 kHz mono WAV.
2. **Whisper** (`openai/whisper-large-v3-turbo` by default) transcribes the audio with timestamps. It uses the model card's long-form settings (temperature fallback, compression-ratio and log-prob thresholds) to reduce repeated or hallucinated sentences, and drops runs of the same sentence.
3. **LLM clean-up** fixes Persian ASR errors (misspellings, spacing, the zero-width non-joiner, ی/ک, punctuation) without changing the content. If the corrected text is much shorter or longer than the input, the original is kept, since that usually means the model summarised instead of correcting.
4. **LLM notes**: one call for short recordings, or notes per part followed by a merge for long ones. Every key point keeps its `[mm:ss]` timestamp. For lectures and tutorials, the speaker's recommended steps become the action items.
5. **Evaluation**: WER and CER against a hand-corrected reference, before and after clean-up, with Persian-specific normalisation. Several Whisper models can be compared on the same clip.

The LLM is either a hosted model through OpenRouter or an open-source model (Qwen2.5-7B-Instruct by default) loaded in 4-bit on the same GPU.

## Outputs

| File | Contents |
|---|---|
| `<name>.notes.md` | the notes |
| `<name>.transcript_raw.txt` | Whisper output, in paragraphs with timestamps |
| `<name>.transcript_clean.txt` | the transcript after LLM clean-up |
| `<name>.srt` | subtitles with Whisper timestamps |

## Usage

1. Open `persian_meeting_notes.ipynb` in Google Colab and select a T4 GPU runtime.
2. For the OpenRouter backend, add `OPENROUTER_API_KEY` in Colab Secrets (key icon on the left). For `LLM_BACKEND = "local"`, no key is needed.
3. Edit the settings cell (audio path, notes language, models), then run the cells in order. Leave `AUDIO_PATH` empty to upload a file.
4. The last cell starts the Gradio app for uploads or microphone recordings.

## Results

<!-- TODO: fill in from the evaluation cells on your own 2-minute clip -->

| Whisper model | Transcript | WER | CER |
|---|---|---|---|
| whisper-large-v3-turbo | raw | | |
| whisper-large-v3-turbo | LLM clean-up | | |

## Notes

- `whisper-large-v3-turbo` was not trained for translation, so it transcribes Persian, and English output comes from the LLM.
- Clean-up and notes quality depends a lot on the LLM's Persian. Small local models are noticeably weaker than large hosted ones.
- Check the notes against the recording before sharing them. The LLM can still misread unclear speech.
