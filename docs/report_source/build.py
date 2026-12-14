import sys,re,html,subprocess,pathlib,base64
S=pathlib.Path(__file__).parent; sys.path.insert(0,str(S)); from content import *
from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
out=pathlib.Path(sys.argv[1])
NAVY=RGBColor(0x1B,0x3A,0x5C); GREY=RGBColor(0x4B,0x55,0x63)
d=Document(); sec=d.sections[0]; sec.page_width,sec.page_height=Cm(21),Cm(29.7)
sec.left_margin=sec.right_margin=Cm(2); sec.top_margin=Cm(2); sec.bottom_margin=Cm(2)
def sty(n,size,bold=False,color=None,before=0,after=6,keep=False,ls=None):
    s=d.styles[n]; s.font.name='Calibri'; s.font.size=Pt(size); s.font.bold=bold; s.font.italic=False
    rf=s.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf.attrib):
        if 'heme' in a: del rf.attrib[a]
    for a in ('w:ascii','w:hAnsi','w:cs','w:eastAsia'): rf.set(qn(a),'Calibri')
    if color is not None: s.font.color.rgb=color
    f=s.paragraph_format; f.space_before,f.space_after=Pt(before),Pt(after); f.keep_with_next=keep
    if ls: f.line_spacing=ls
    return s
sty('Normal',11,after=7,ls=1.12); sty('Title',26,True,NAVY,0,2,True); sty('Subtitle',14,False,GREY,0,6,True)
b=d.styles['Title'].element.pPr.find(qn('w:pBdr'))
if b is not None: d.styles['Title'].element.pPr.remove(b)
sty('Heading 1',16,True,NAVY,18,6,True); sty('Heading 2',12.5,True,NAVY,11,3,True); sty('Caption',9.5,False,GREY,2,10)
sty('List Bullet',11,after=3,ls=1.1); sty('List Number',11,after=3,ls=1.1)
def runs(p,t,size=None,color=None,bold=None):
    for i,x in enumerate(re.split(r'\*\*',t)):
        if x:
            r=p.add_run(x); r.bold=True if (i%2 or bold) else None
            if size: r.font.size=Pt(size)
            if color is not None: r.font.color.rgb=color
def el(tag,**k):
    e=OxmlElement(tag)
    for a,v in k.items(): e.set(qn('w:'+a),str(v))
    return e
def fresh_num():
    n=d.part.numbering_part.element; base=d.styles['List Number'].element.pPr.numPr.numId.val
    ab=[x for x in n.findall(qn('w:num')) if x.numId==base][0].abstractNumId.val
    num=n.add_num(ab); num.add_lvlOverride(0).add_startOverride(1); return num.numId
def table(h,rows,w):
    t=d.add_table(rows=1+len(rows),cols=len(h)); t.alignment=WD_TABLE_ALIGNMENT.LEFT; t.autofit=False
    pr=t._tbl.tblPr
    bd=el('w:tblBorders')
    for s in ('top','bottom','insideH'): bd.append(el('w:'+s,val='single',sz=4,space=0,color='C9D1DB'))
    pr.append(bd); m=el('w:tblCellMar')
    for s,v in (('top',55),('left',100),('bottom',55),('right',100)): m.append(el('w:'+s,w=v,type='dxa'))
    pr.append(m)
    for g,x in zip(t._tbl.tblGrid.findall(qn('w:gridCol')),w): g.set(qn('w:w'),str(int(x*567)))
    num=[all(re.match(r'^\**[\d.]+\**$',r[j]) for r in rows) for j in range(len(h))]
    for i,r in enumerate([h]+rows):
        tp=t.rows[i]._tr.get_or_add_trPr(); tp.append(el('w:cantSplit'))
        if i==0: tp.append(el('w:tblHeader'))
        for j,x in enumerate(r):
            c=t.cell(i,j); c.width=Cm(w[j]); p=c.paragraphs[0]; p.paragraph_format.space_after=Pt(0); p.paragraph_format.line_spacing=1.0
            if num[j]: p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            if len(rows)<=9 and i<len(rows) and len(h)!=3 or i==0 or (len(rows)<=6 and i<len(rows)): p.paragraph_format.keep_with_next=True
            runs(p,x,10,RGBColor(255,255,255) if i==0 else None,i==0)
            if i==0: c._tc.get_or_add_tcPr().append(el('w:shd',val='clear',color='auto',fill='1B3A5C'))
    s=d.add_paragraph(); s.paragraph_format.space_after=Pt(4); s.paragraph_format.line_spacing=Pt(6)
# html
H=[]; inl=lambda t: re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',html.escape(t,quote=False))
d.add_paragraph(TITLE,'Title'); d.add_paragraph(SUB,'Subtitle')
p=d.add_paragraph(); runs(p,META,10,GREY); p.paragraph_format.space_after=Pt(4)
pb=el('w:pBdr'); pb.append(el('w:bottom',val='single',sz=8,space=6,color='1B3A5C')); p._p.get_or_add_pPr().append(pb)
H.append(f'<header><h1 class=t>{TITLE}</h1><p class=s>{SUB}</p><p class=m>{META}</p></header>')
for i,c in enumerate(C):
    k=c[0]
    if k in('h1','h2','h1pb'):
        q=d.add_heading(c[1],2 if k=='h2' else 1); q.paragraph_format.page_break_before=True if k=='h1pb' else None
        H.append(f'<{"h3" if k=="h2" else "h2"}{" class=pb" if k=="h1pb" else ""}>{inl(c[1])}</{"h3" if k=="h2" else "h2"}>')
    elif k=='p':
        q=d.add_paragraph(); runs(q,c[1]); nx=i+1<len(C) and C[i+1][0] in('table','num','code','img')
        if nx: q.paragraph_format.keep_with_next=True
        H.append(f'<p{" class=k" if nx else ""}>{inl(c[1])}</p>')
    elif k in('b','num'):
        n=fresh_num() if k=='num' else None
        for x in c[1]:
            q=d.add_paragraph(style='List Bullet' if k=='b' else 'List Number'); runs(q,x)
            if n:
                pp=q._p.get_or_add_pPr().get_or_add_numPr(); pp.get_or_add_ilvl().val=0; pp.get_or_add_numId().val=n
        q.paragraph_format.space_after=Pt(8)
        g='ul' if k=='b' else 'ol'; H.append(f'<{g}>'+''.join(f'<li>{inl(x)}</li>' for x in c[1])+f'</{g}>')
    elif k=='img':
        q=d.add_paragraph(); q.alignment=WD_ALIGN_PARAGRAPH.CENTER; q.paragraph_format.keep_with_next=True; q.paragraph_format.space_after=Pt(2)
        s=q.add_run().add_picture(str(S/c[1]),width=Cm(c[4])); s._inline.docPr.set('descr',c[3])
        q=d.add_paragraph(c[2],'Caption')
        H.append(f'<figure><img style="width:{c[4]}cm" alt="{html.escape(c[3])}" src="data:image/png;base64,{base64.b64encode((S/c[1]).read_bytes()).decode()}"><figcaption>{inl(c[2])}</figcaption></figure>')
    elif k=='code':
        q=d.add_paragraph(); r=q.add_run(c[1]); r.font.name='Consolas'; r.font.size=Pt(10); q._p.get_or_add_pPr().append(el('w:shd',val='clear',color='auto',fill='EEF2F6'))
        H.append(f'<pre>{html.escape(c[1])}</pre>')
    elif k=='table':
        table(*c[1:]); h,rows,w=c[1:]
        num=[all(re.match(r'^\**[\d.]+\**$',r[j]) for r in rows) for j in range(len(h))]
        a=lambda j:' class=n' if num[j] else ''
        H.append(f'<table{" class=keep" if len(rows)<=9 and h[0]!="Decision" else ""}><colgroup>'+''.join(f'<col style="width:{x}cm">' for x in w)+'</colgroup><thead><tr>'+''.join(f'<th{a(j)}>{inl(x)}</th>' for j,x in enumerate(h))+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td{a(j)}>{inl(x)}</td>' for j,x in enumerate(r))+'</tr>' for r in rows)+'</tbody></table>')
# footer
p=sec.footer.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.RIGHT; runs(p,TITLE+'  |  Page ',9,GREY)
for t,x in (('begin',None),(None,'PAGE'),('end',None)):
    r=p.add_run(); r.font.size=Pt(9); r.font.color.rgb=GREY
    if t: r._r.append(el('w:fldChar',fldCharType=t))
    else:
        e=el('w:instrText'); e.text=x; r._r.append(e)
d.core_properties.title=TITLE; d.core_properties.author=''; d.core_properties.subject=SUB; d.core_properties.comments=''
d.save(out/'progress_report.docx')
css='''@page{size:A4;margin:2cm;@bottom-right{content:"'''+TITLE+'''  |  Page " counter(page);font:9pt Calibri;color:#4B5563}}
body{font:11pt/1.38 Calibri;color:#111827;margin:0}header{border-bottom:1.5pt solid #1B3A5C;padding-bottom:6pt;margin-bottom:4pt}
.t{font-size:26pt;line-height:1.15;color:#1B3A5C;margin:0}.s{font-size:14pt;color:#4B5563;margin:2pt 0 6pt}.m{font-size:10pt;color:#4B5563;margin:0}
h2{font-size:16pt;color:#1B3A5C;margin:18pt 0 6pt;break-after:avoid}h3{font-size:12.5pt;color:#1B3A5C;margin:11pt 0 3pt;break-after:avoid}.pb{break-before:page;margin-top:0}
p{margin:0 0 7pt;orphans:2;widows:2}.k{break-after:avoid}ul,ol{margin:0 0 8pt;padding-left:.65cm}li{margin-bottom:3pt;break-inside:avoid}
figure{margin:4pt 0 10pt;text-align:center;break-inside:avoid}figure img{max-width:100%}figcaption{text-align:left;font-size:9.5pt;color:#4B5563;margin-top:3pt}
table{border-collapse:collapse;width:17cm;table-layout:fixed;font-size:10pt;line-height:1.25;margin:3pt 0 10pt}.keep{break-inside:avoid}tr{break-inside:avoid}
th{background:#1B3A5C;color:#fff;text-align:left;print-color-adjust:exact;-webkit-print-color-adjust:exact}th,td{padding:3pt 5pt;vertical-align:top;border-bottom:.5pt solid #C9D1DB}.n{text-align:center}
pre{background:#EEF2F6;font:10pt Consolas;padding:5pt 7pt;print-color-adjust:exact;-webkit-print-color-adjust:exact}'''
(S/'r.html').write_text(f'<!doctype html><html lang=en><meta charset=utf-8><title>{TITLE}</title><style>{css}</style><body>'+'\n'.join(H),encoding='utf-8')
subprocess.run([r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless','--disable-gpu','--no-pdf-header-footer',f'--user-data-dir={S/"edge"}',f'--print-to-pdf={out/"progress_report.pdf"}',(S/'r.html').as_uri()],timeout=90,capture_output=True)
import pymupdf
for i,pg in enumerate(pymupdf.open(out/'progress_report.pdf')): pg.get_pixmap(dpi=70).save(S/f'p{i+1}.png'); print(i+1,len(pg.get_text()))
