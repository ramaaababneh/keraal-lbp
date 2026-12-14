import sys,copy,pathlib
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
f=str(pathlib.Path(__file__).parent/'progress_report.docx'); d=Document(f); st=d.styles.element
rpr=st.find(qn('w:docDefaults')).find(qn('w:rPrDefault')).find(qn('w:rPr')); o=rpr.find(qn('w:rFonts'))
if o is not None: rpr.remove(o)
e=OxmlElement('w:rFonts'); [e.set(qn('w:'+a),'Calibri') for a in ('ascii','hAnsi','eastAsia','cs')]; rpr.insert(0,e)
by={s.get(qn('w:styleId')):s for s in st.findall(qn('w:style'))}
for i in ('Title','Subtitle','Heading1','Heading2'):
    c=by.get(i+'Char')
    if c is not None:
        o=c.find(qn('w:rPr'))
        if o is not None: c.remove(o)
        c.append(copy.deepcopy(by[i].find(qn('w:rPr'))))
d.save(f); d=Document(f); t='\n'.join(p.text for p in d.paragraphs)
print(len(d.tables),len(d.inline_shapes),'0.79' in t,'cautious' in t,'@@' in t)
