
import re

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove common publisher identifiers
    text = re.sub(
        r"\b(reuters|associated press|ap news)\b",
        " ",
        text
    )

    # Remove common news datelines
    text = re.sub(
        r"\b[a-z]+(?:\s+[a-z]+)?\s+\(reuters\)\b",
        " ",
        text
    )

    # Keep alphabetic text
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()
