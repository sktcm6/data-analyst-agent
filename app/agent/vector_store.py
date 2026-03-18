import faiss
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer

class AnalysisVectorStore:
    def __init__(self, index_path: str = None):
        if index_path is None:
            index_path = os.path.join(os.path.dirname(__file__), "..", "..", "faiss_index")
        self.index_path = index_path
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        self.index = None
        self.documents = []
        
        # 确保目录存在
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        if os.path.exists(self.index_path + ".faiss"):
            self.load()
    
    def add_analysis(self, question: str, answer: str, code: str = None):
        embedding = self.model.encode([question])[0]
        
        if self.index is None:
            dimension = embedding.shape[0]
            self.index = faiss.IndexFlatL2(dimension)
            self.index = faiss.IndexIDMap(self.index)
        
        doc_id = len(self.documents)
        self.index.add_with_ids(
            np.array([embedding]).astype('float32'), 
            np.array([doc_id])
        )
        
        self.documents.append({
            'id': doc_id,
            'question': question,
            'answer': answer,
            'code': code
        })
        
        self.save()
    
    def search_similar(self, question: str, top_k=3):
        if self.index is None or self.index.ntotal == 0:
            return []
        
        embedding = self.model.encode([question])[0]
        distances, indices = self.index.search(
            np.array([embedding]).astype('float32'), 
            min(top_k, self.index.ntotal)
        )
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0:
                doc = self.documents[idx]
                doc['similarity_score'] = float(distances[0][i])
                results.append(doc)
        
        return results
    
    def save(self):
        if self.index:
            faiss.write_index(self.index, f"{self.index_path}.faiss")
        with open(f"{self.index_path}.pkl", 'wb') as f:
            pickle.dump(self.documents, f)
    
    def load(self):
        if os.path.exists(f"{self.index_path}.faiss"):
            self.index = faiss.read_index(f"{self.index_path}.faiss")
        if os.path.exists(f"{self.index_path}.pkl"):
            with open(f"{self.index_path}.pkl", 'rb') as f:
                self.documents = pickle.load(f)