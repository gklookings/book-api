"""
Shared machinery for the spoken conversations (Alwaraq Voice, Dairalaqool Voice).

Speech in, speech out over WebRTC, with Pipecat:
    mic -> streaming STT (speech only) -> passages for the question -> LLM (streamed)
        -> TTS sentence by sentence -> speaker

A product supplies only what is its own: how to find passages for a question,
its prompts, its settings and its routes. Everything here is product-agnostic
and imports nothing from `app/`, `alwaraq_voice/` or `dairalaqool_voice/`.

    env.py        settings read from the environment and .env files
    passages.py   the Passage a search returns
    db.py         a read-only Postgres connection pool
    stt.py        OpenAI streaming STT that sends only the listener's speech
    context.py    puts the passages in front of the LLM before each answer
    call.py       one call: the Pipecat pipeline
    webrtc.py     the offer / ICE handling and the process-wide call registry
"""
