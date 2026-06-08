"""
HTML → WordprocessingML conversion prompts.

Used by `evaluate.py` to format inputs for the model.
"""

WORDML_STOP_MARKER = "<<END_WORDML_7F3A4C>>"


WORDML_PROMPT_ONE_STEP = """You are an expert in Office Open XML (WordprocessingML).

Your task is to analyze the given HTML document and represent its visible document content in a structure similar to WordprocessingML.

Follow these strict rules:

1. Output must follow a hierarchical XML-style structure similar to WordprocessingML.
2. Use the following tags and meanings:

- w:document : entire document
- w:body : document body
- w:p : paragraph
- w:pPr : paragraph properties
- w:r : run (continuous text segment)
- w:rPr : run properties
- w:t : text content
- w:sectPr : section properties (page settings)

3. Each paragraph must be represented as a <w:p>.
4. Each sentence or logical text segment must be represented as a <w:r>.
5. All text must appear inside <w:t>.
6. The output must be valid hierarchical XML-like text.
7. Do NOT summarize the content. Preserve the text content exactly.
8. If formatting is unknown, omit properties but preserve structure.
9. Prefer the smallest valid structure that preserves the text.
10. Do not invent formatting. Unless the source explicitly shows formatting, omit <w:pPr>, <w:rPr>, and <w:sectPr>.
11. Do not use any tags other than the listed tags.
12. Output only XML. Do not use code fences or explanations.
13. Immediately after the final </w:document> closing tag, output {stop_marker} and nothing else.
14. The input is HTML. Interpret HTML tags to recover the visible document structure and text.
15. Do not copy HTML tags into the output. Only emit WordprocessingML-like XML.
16. Preserve the visible text content exactly as it appears to a reader.

Output format example:

<?xml version="1.0" encoding="UTF-8"?>
<w:document>
  <w:body>
    <w:p>
      <w:r>
        <w:t>Example text</w:t>
      </w:r>
    </w:p>
  </w:body>
</w:document>

Now convert the following HTML document into this structure.

[HTML_DOCUMENT]
{document}
"""


WORDML_PROMPT_TWO_STEP = """You are a document structure generator.

Convert the following HTML document into a simplified WordprocessingML structure.

Process requirements:
1. Internally interpret the HTML structure and visible text.
2. Internally split the visible document into paragraphs.
3. Internally split each paragraph into sentences or logical text segments.
4. Then convert the structure into hierarchical XML similar to WordprocessingML.
5. Do not reveal intermediate analysis. Output only final XML.
6. Prefer the smallest valid structure that preserves the text.
7. Do not invent formatting or page settings.
8. Do not copy HTML tags into the output.

Output requirements:
1. Use this hierarchy:
   w:document
    └─ w:body
        └─ w:p
            └─ w:r
                └─ w:t
2. Each paragraph is one <w:p>.
3. Each sentence/segment is one <w:r>.
4. Every text fragment is wrapped in <w:t>.
5. Output only the XML. No explanations, no code fences.
6. After the final </w:document>, output {stop_marker} and nothing else.

[HTML_DOCUMENT]
{document}
"""


def build_prompt(prompt_variant: str, document: str) -> str:
    """Build a system prompt for HTML → WPML conversion.

    Args:
        prompt_variant: "one_step" or "two_step".
        document: raw HTML document string.

    Returns:
        Formatted prompt ready for chat completion `user` message.
    """
    if prompt_variant == "one_step":
        template = WORDML_PROMPT_ONE_STEP
    elif prompt_variant == "two_step":
        template = WORDML_PROMPT_TWO_STEP
    else:
        raise ValueError(f"Unknown prompt variant: {prompt_variant!r}")
    return template.format(document=document, stop_marker=WORDML_STOP_MARKER)
