import re
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger(__name__)

class ContextLoader:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """Initialize the context loader with configurable chunk sizes.
        
        Args:
            chunk_size: Maximum size of each context chunk
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def load_context(self, context_file: str) -> List[Dict[str, str]]:
        """Load and split context from a file.
        
        Args:
            context_file: Path to the context file
            
        Returns:
            List of dictionaries containing chunks and their metadata
        """
        try:
            with open(context_file, 'r', encoding='utf-8') as f:
                context_text = f.read().strip()
            
            # Check if file is empty or contains only whitespace
            if not context_text:
                logger.warning(f"Context file {context_file} is empty")
                return []
            
            # Split text into chunks
            chunks = self.text_splitter.split_text(context_text)
            
            # Process each chunk with metadata
            processed_chunks = []
            for i, chunk in enumerate(chunks):
                processed_chunks.append({
                    'text': chunk,
                    'metadata': {
                        'chunk_id': i,
                        'total_chunks': len(chunks),
                        'type': 'library_context'
                    }
                })
            
            logger.info(f"Loaded and split context into {len(chunks)} chunks")
            return processed_chunks
            
        except Exception as e:
            logger.error(f"Error loading context file: {str(e)}")
            raise
