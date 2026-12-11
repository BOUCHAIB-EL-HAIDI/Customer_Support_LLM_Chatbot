from difflib import SequenceMatcher

def text_similarity(reference, prediction):
    return SequenceMatcher(
        None,
        reference.lower().strip(),
        prediction.lower().strip()
    ).ratio()
