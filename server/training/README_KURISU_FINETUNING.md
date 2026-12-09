# Kurisu Fine-Tuning & Persona Alignment Pack (Amadeus Edition)

This directory contains everything needed to train, run, and inject the authentic persona of **Makise Kurisu (Amadeus)** across OpenAmadeus's canon-scoped personas.

## Pack Contents

- `exemplars_amadeus_kurisu.jsonl`, `exemplars_makise_kurisu.jsonl`, `exemplars_amadeus_real.jsonl`: Curated trilingual (`PT-BR` / `EN` / `JA`) ChatML exemplar packs isolated per persona and automatically indexed on startup by `lifespan.py`.
- `kurisu_finetuning_dataset_enhanced.jsonl`: **154 refined conversation pairs** in ChatML/OpenAI format with system prompts and inline control tags (`<!--emotion:...-->`, `<!--pose:...-->`, `<!--camera:...-->`, `<!--remember:...-->`).
- `kurisu_finetuning_dataset.jsonl`: Base dataset with 49 conversation turns.
- `kurisu_finetuning_system.md`: Complete persona specification covering tone, relationship dynamics, scientific epistemology, and anti-caricature guidelines.
- `../personas/` (`amadeus_kurisu.json`, `makise_kurisu.json`, `amadeus_real.json`): Canonical persona definitions, language profiles, and starter memories.
- `unsloth_finetuning.py`: Ready-to-run LoRA training script for Google Colab (free T4 GPU) completing in ~15 minutes.
- `Modelfile`: Ollama Modelfile to create a local custom model with one command: `ollama create amadeus-kurisu -f Modelfile`.
- `../scripts/mine_vn_exemplars.py`: Optional script to mine stratified, anti-cliché local exemplars (`exemplars_*_local.jsonl`) from local *sc3tools* VN script dumps placed in `vn_scripts/sg0/` and `vn_scripts/sg1/`.

---

## How to Run (3 Methods)

### Method 1: Google Colab LoRA Fine-Tuning (Free T4 GPU)
1. Open a notebook in [Google Colab](https://colab.research.google.com/) and select **Runtime > T4 GPU**.
2. Upload `unsloth_finetuning.py` and `kurisu_finetuning_dataset_enhanced.jsonl`.
3. Run:
   ```bash
   pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
   pip install --no-deps "xformers<0.0.27" trl peft accelerate bitsandbytes
   python unsloth_finetuning.py
   ```
4. In ~15 minutes, your LoRA adapter is trained and ready to download or export to GGUF.

### Method 2: Local Ollama Model (No Training Required)
1. Install [Ollama](https://ollama.com).
2. From `server/training`, run:
   ```bash
   ollama create amadeus-kurisu -f Modelfile
   ollama run amadeus-kurisu
   ```

### Method 3: Dynamic Few-Shot RAG in OpenAmadeus (Automatic)
The OpenAmadeus backend (`server/main.py` + `server/app/db/memory_store.py`) automatically indexes the exemplar packs in this directory into ChromaDB (scoped by `persona_id` and `source_tag`). On every user turn, the runtime retrieves the most semantically relevant dialogue exemplars for the active persona and language and injects them into the LLM prompt—giving standard cloud or local models (Gemini, Gemma 4, Llama, Qwen) consistent in-character cadence without mandatory fine-tuning.
