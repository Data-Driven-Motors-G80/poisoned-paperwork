import json, os, sys, tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT=Path('/project2/yzhao010_1531/csci_699_new_arch/poisoned-paperwork')
path=ROOT/'notebooks/05_attack_analysis.ipynb'
out=ROOT/'reports/final/donut'
out.mkdir(parents=True,exist_ok=True)
os.environ['PP_DONUT_REPO_ROOT']=str(ROOT)
os.environ['MPLBACKEND']='module://matplotlib_inline.backend_inline'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
with tempfile.TemporaryDirectory(prefix='donut-notebook-') as temp:
    kernel=Path(temp)/'kernels/python3'; kernel.mkdir(parents=True)
    (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='paperwork',language='python')))
    os.environ['JUPYTER_PATH']=temp+os.pathsep+os.environ.get('JUPYTER_PATH','')
    notebook=nbformat.read(path,as_version=4)
    client=NotebookClient(notebook,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
    try:
        client.execute()
    finally:
        nbformat.write(notebook,path)
    errors=[o for c in notebook.cells if c.cell_type=='code' for o in c.get('outputs',[]) if o.output_type=='error']
    if errors: raise RuntimeError(errors)
    body,_=HTMLExporter().from_notebook_node(notebook)
    (out/'05_attack_analysis.html').write_text(body,encoding='utf-8')
    print('EXECUTED',sum(c.cell_type=='code' for c in notebook.cells),'code cells; zero errors')
    print('FIGURES',len(list(out.glob('*.png'))))
