"""Executado no ambiente do conversor para registrar tipos reais de tensores."""
import sys,json,collections
sys.path.insert(0,sys.argv[1])
from gguf import GGUFReader
r=GGUFReader(sys.argv[2])
f=r.fields['general.file_type']
file_type=int(f.parts[f.data[0]].reshape(-1)[0])
print(json.dumps({'general_file_type':file_type,'tensor_types':dict(collections.Counter(t.tensor_type.name for t in r.tensors)),'tensor_count':len(r.tensors)}))
