"""
Alwaraq Voice: a speech-in / speech-out conversation about ONE book.

A separate service from the main book-api (`app/`): its own virtualenv, its own
process and port, its own database pool. It imports nothing from `app/` and
only READS the shared `books` table (and, for the title, `alwaraq_books`).

Pipeline per call (Pipecat, WebRTC):
    mic -> streaming STT -> book passages for the question -> LLM (streamed)
        -> TTS sentence by sentence -> speaker
"""
