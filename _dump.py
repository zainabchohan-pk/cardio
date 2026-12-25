from docx import Document
d = Document(r"d:\cardio check\CardioCheck_Report.docx")
for p in d.paragraphs:
    if p.text.strip():
        print(f"[{p.style.name}] {p.text}")
s = d.sections[0]
print("FOOTER XML has PAGE:", "PAGE" in s.footer._element.xml)
n = d.styles["Normal"]
print("Normal:", n.font.name, n.font.size.pt, n.paragraph_format.line_spacing, n.paragraph_format.alignment)
