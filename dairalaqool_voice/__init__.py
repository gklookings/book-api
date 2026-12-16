"""
Dairalaqool Voice: a speech-in / speech-out conversation with al-Mutanabbi,
in the first person, about his diaries «يوميات دير العاقول».

Runs inside the main book-api process, like Alwaraq Voice, and shares its call
machinery (`voice_core`). The knowledge is the WHOLE `dairalaqool` collection
(no book id), held in memory and only READ from the database.
"""
