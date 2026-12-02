"""Release integrity and dataset boundaries, independent of optional Torch assets."""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import unittest
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/release'

class ReleaseDataTests(unittest.TestCase):
    def test_release_input_checksums(self):
        manifest=json.loads((DATA/'manifest.json').read_text())
        for item in manifest['files']:
            with self.subTest(path=item['path']):
                self.assertEqual(hashlib.sha256((DATA/item['path']).read_bytes()).hexdigest(),item['sha256'])

    def test_only_external_methods_in_baseline_snapshot(self):
        f=pd.read_csv(DATA/'baselines/benchmark_277.tsv',sep='\t',dtype={'case_id':str})
        self.assertEqual(set(f.method),{'GADO','Phen2Gene','CADA'})
        self.assertEqual(f.groupby('method').case_id.nunique().tolist(),[277,277,277])

    def test_clinical_release_is_deidentified_and_case_complete(self):
        f=pd.read_csv(DATA/'clinical_21/cases.tsv',sep='\t',dtype={'case_id':str})
        self.assertEqual(f.case_id.tolist(),[f'{i:02}' for i in range(1,22)])
        self.assertEqual(set(f.columns),{'cohort','case_id','causal_gene','hpo_terms'})
        self.assertEqual(f.causal_gene.nunique(),20)

    def test_frozen_training_splits_are_disjoint(self):
        splits=[]
        for name in ['train','val','test']:
            f=pd.read_csv(DATA/f'training_splits/{name}_omims.tsv',sep='\t')
            splits.append(set(f.iloc[:,0].astype(str)))
        for i in range(3):
            for j in range(i):self.assertFalse(splits[i]&splits[j])

    def test_no_import_requires_archived_source(self):
        for path in (ROOT/'source').rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('source.'):
                    module=ROOT.joinpath(*node.module.split('.'))
                    with self.subTest(file=str(path),module=node.module):
                        self.assertTrue(module.with_suffix('.py').exists() or (module/'__init__.py').exists())

if __name__=='__main__':unittest.main()
