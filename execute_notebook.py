import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

def execute_nb():
    with open('credit_risk_analysis.ipynb', 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
        
    ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
    ep.preprocess(nb, {'metadata': {'path': '.'}})
    
    with open('credit_risk_analysis.ipynb', 'w', encoding='utf-8') as f:
        nbformat.write(nb, f)
        
    print("[EXECUTE] Jupyter notebook executed and output saved successfully.")

if __name__ == '__main__':
    execute_nb()
