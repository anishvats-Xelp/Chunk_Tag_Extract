"""
Chunking strategies for document processing.
Includes markdown-aware, semantic, and traditional chunking methods.
"""

import re
from typing import List, Dict, Tuple
from abc import ABC, abstractmethod


class ChunkingStrategy(ABC):
    """Abstract base class for chunking strategies."""
    
    @abstractmethod
    def chunk(self, text: str) -> List[Dict]:
        """
        Chunk the text according to the strategy.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        pass


class FixedSizeChunking(ChunkingStrategy):
    """Traditional fixed-size chunking with overlap."""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        """
        Initialize fixed-size chunking.
        
        Args:
            chunk_size: Number of characters per chunk
            overlap: Number of overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk(self, text: str) -> List[Dict]:
        """Split document into fixed-size overlapping chunks."""
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            
            # Try to break at sentence or paragraph boundary
            if end < len(text):
                last_period = chunk_text.rfind('.')
                last_newline = chunk_text.rfind('\n')
                break_point = max(last_period, last_newline)
                
                if break_point > self.chunk_size * 0.7:  # At least 70% of chunk size
                    chunk_text = chunk_text[:break_point + 1]
                    end = start + break_point + 1
            
            chunks.append({
                'id': chunk_id,
                'text': chunk_text.strip(),
                'start_pos': start,
                'end_pos': end,
                'strategy': 'fixed_size'
            })
            
            chunk_id += 1
            start = end - self.overlap
        
        return chunks


class MarkdownAwareChunking(ChunkingStrategy):
    """
    Markdown-aware chunking that respects document structure.
    
    Features:
    - Respects markdown headers (H1-H6)
    - Keeps sections together when possible
    - Never splits code blocks, tables, or lists
    - Maintains document hierarchy
    - Falls back to sentence splitting for large sections
    """
    
    def __init__(self, max_chunk_size: int = 1000, min_chunk_size: int = 200):
        """
        Initialize markdown-aware chunking.
        
        Args:
            max_chunk_size: Maximum characters per chunk
            min_chunk_size: Minimum characters per chunk (for combining small sections)
        """
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
    
    def chunk(self, text: str) -> List[Dict]:
        """Split document respecting markdown structure."""
        # First, identify all markdown structural elements
        elements = self._parse_markdown_structure(text)
        
        # Group elements into chunks
        chunks = self._group_elements_into_chunks(elements)
        
        # Add metadata
        for i, chunk in enumerate(chunks):
            chunk['id'] = i
            chunk['strategy'] = 'markdown_aware'
        
        return chunks
    
    def _parse_markdown_structure(self, text: str) -> List[Dict]:
        """
        Parse markdown document into structural elements.
        
        Returns:
            List of elements with type, content, level, and position
        """
        elements = []
        lines = text.split('\n')
        current_pos = 0
        i = 0
        
        while i < len(lines):
            line = lines[i]
            
            # Check for headers (# Header)
            header_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            if header_match:
                level = len(header_match.group(1))
                content = line
                elements.append({
                    'type': 'header',
                    'level': level,
                    'content': content,
                    'start_pos': current_pos,
                    'end_pos': current_pos + len(line)
                })
                current_pos += len(line) + 1
                i += 1
                continue
            
            # Check for code blocks (```...```)
            if line.strip().startswith('```'):
                code_block, lines_consumed = self._extract_code_block(lines[i:])
                elements.append({
                    'type': 'code_block',
                    'level': 0,
                    'content': code_block,
                    'start_pos': current_pos,
                    'end_pos': current_pos + len(code_block)
                })
                current_pos += len(code_block) + lines_consumed
                i += lines_consumed
                continue
            
            # Check for tables (| ... |)
            if '|' in line and i + 1 < len(lines) and '|' in lines[i + 1]:
                table, lines_consumed = self._extract_table(lines[i:])
                elements.append({
                    'type': 'table',
                    'level': 0,
                    'content': table,
                    'start_pos': current_pos,
                    'end_pos': current_pos + len(table)
                })
                current_pos += len(table) + lines_consumed
                i += lines_consumed
                continue
            
            # Check for lists (-, *, +, or numbered)
            if re.match(r'^[\s]*[-*+]\s+', line) or re.match(r'^[\s]*\d+\.\s+', line):
                list_block, lines_consumed = self._extract_list(lines[i:])
                elements.append({
                    'type': 'list',
                    'level': 0,
                    'content': list_block,
                    'start_pos': current_pos,
                    'end_pos': current_pos + len(list_block)
                })
                current_pos += len(list_block) + lines_consumed
                i += lines_consumed
                continue
            
            # Regular paragraph
            if line.strip():
                paragraph, lines_consumed = self._extract_paragraph(lines[i:])
                elements.append({
                    'type': 'paragraph',
                    'level': 0,
                    'content': paragraph,
                    'start_pos': current_pos,
                    'end_pos': current_pos + len(paragraph)
                })
                current_pos += len(paragraph) + lines_consumed
                i += lines_consumed
            else:
                # Empty line
                current_pos += 1
                i += 1
        
        return elements
    
    def _extract_code_block(self, lines: List[str]) -> Tuple[str, int]:
        """Extract a complete code block."""
        code_lines = [lines[0]]  # Opening ```
        i = 1
        
        while i < len(lines):
            code_lines.append(lines[i])
            if lines[i].strip().startswith('```'):
                break
            i += 1
        
        return '\n'.join(code_lines), len(code_lines)
    
    def _extract_table(self, lines: List[str]) -> Tuple[str, int]:
        """Extract a complete markdown table."""
        table_lines = []
        i = 0
        
        while i < len(lines) and '|' in lines[i]:
            table_lines.append(lines[i])
            i += 1
        
        return '\n'.join(table_lines), len(table_lines)
    
    def _extract_list(self, lines: List[str]) -> Tuple[str, int]:
        """Extract a complete list (including nested items)."""
        list_lines = []
        i = 0
        
        while i < len(lines):
            line = lines[i]
            # Check if it's a list item or continuation (indented)
            if (re.match(r'^[\s]*[-*+]\s+', line) or 
                re.match(r'^[\s]*\d+\.\s+', line) or
                (line.strip() and i > 0 and line.startswith('  '))):
                list_lines.append(line)
                i += 1
            else:
                break
        
        return '\n'.join(list_lines), len(list_lines)
    
    def _extract_paragraph(self, lines: List[str]) -> Tuple[str, int]:
        """Extract a complete paragraph (until empty line or special element)."""
        para_lines = []
        i = 0
        
        while i < len(lines):
            line = lines[i]
            # Stop at empty line or special markdown elements
            if (not line.strip() or 
                re.match(r'^#{1,6}\s+', line) or
                line.strip().startswith('```') or
                re.match(r'^[\s]*[-*+]\s+', line) or
                re.match(r'^[\s]*\d+\.\s+', line) or
                '|' in line):
                break
            para_lines.append(line)
            i += 1
        
        return '\n'.join(para_lines), len(para_lines)
    
    def _group_elements_into_chunks(self, elements: List[Dict]) -> List[Dict]:
        """Group elements into chunks respecting structure and size limits."""
        chunks = []
        current_chunk = []
        current_size = 0
        current_header = None
        
        for element in elements:
            element_size = len(element['content'])
            
            # If element is a header, it might start a new section
            if element['type'] == 'header':
                # Save current chunk if it exists
                if current_chunk:
                    chunks.append(self._create_chunk_from_elements(
                        current_chunk, current_header
                    ))
                    current_chunk = []
                    current_size = 0
                
                current_header = element
                current_chunk.append(element)
                current_size += element_size
                continue
            
            # Special elements (code, table, list) should not be split
            if element['type'] in ['code_block', 'table', 'list']:
                # If adding this would exceed max size, save current chunk first
                if current_size + element_size > self.max_chunk_size and current_chunk:
                    chunks.append(self._create_chunk_from_elements(
                        current_chunk, current_header
                    ))
                    current_chunk = []
                    current_size = 0
                    # Keep header for context
                    if current_header:
                        current_chunk.append(current_header)
                        current_size += len(current_header['content'])
                
                current_chunk.append(element)
                current_size += element_size
                continue
            
            # Regular paragraphs
            if element['type'] == 'paragraph':
                # If this paragraph is too large, split it by sentences
                if element_size > self.max_chunk_size:
                    # Save current chunk
                    if current_chunk:
                        chunks.append(self._create_chunk_from_elements(
                            current_chunk, current_header
                        ))
                        current_chunk = []
                        current_size = 0
                    
                    # Split large paragraph by sentences
                    sentence_chunks = self._split_by_sentences(
                        element['content'], 
                        current_header
                    )
                    chunks.extend(sentence_chunks)
                    continue
                
                # Check if adding this paragraph exceeds max size
                if current_size + element_size > self.max_chunk_size:
                    # Save current chunk
                    if current_chunk:
                        chunks.append(self._create_chunk_from_elements(
                            current_chunk, current_header
                        ))
                        current_chunk = []
                        current_size = 0
                        # Keep header for context
                        if current_header:
                            current_chunk.append(current_header)
                            current_size += len(current_header['content'])
                
                current_chunk.append(element)
                current_size += element_size
        
        # Add final chunk
        if current_chunk:
            chunks.append(self._create_chunk_from_elements(
                current_chunk, current_header
            ))
        
        return chunks
    
    def _create_chunk_from_elements(self, elements: List[Dict], header: Dict = None) -> Dict:
        """Create a chunk dictionary from elements."""
        text_parts = [elem['content'] for elem in elements]
        text = '\n\n'.join(text_parts)
        
        return {
            'text': text.strip(),
            'start_pos': elements[0]['start_pos'],
            'end_pos': elements[-1]['end_pos'],
            'header': header['content'] if header else None,
            'header_level': header['level'] if header else None,
            'element_types': [elem['type'] for elem in elements]
        }
    
    def _split_by_sentences(self, text: str, header: Dict = None) -> List[Dict]:
        """Split large text by sentences when it exceeds max chunk size."""
        # Simple sentence splitting (can be improved with NLP)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            if current_size + sentence_size > self.max_chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text.strip(),
                    'start_pos': 0,  # Approximate
                    'end_pos': len(chunk_text),
                    'header': header['content'] if header else None,
                    'header_level': header['level'] if header else None,
                    'element_types': ['paragraph']
                })
                current_chunk = []
                current_size = 0
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        # Add final chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text.strip(),
                'start_pos': 0,
                'end_pos': len(chunk_text),
                'header': header['content'] if header else None,
                'header_level': header['level'] if header else None,
                'element_types': ['paragraph']
            })
        
        return chunks


class RecursiveChunking(ChunkingStrategy):
    """
    Recursive chunking that tries multiple separators in order.
    
    Tries to split by:
    1. Double newlines (paragraphs)
    2. Single newlines (lines)
    3. Sentences (periods)
    4. Words (spaces)
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 100):
        """
        Initialize recursive chunking.
        
        Args:
            chunk_size: Target characters per chunk
            overlap: Overlapping characters between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = ['\n\n', '\n', '. ', ' ']
    
    def chunk(self, text: str) -> List[Dict]:
        """Split document using recursive separator strategy."""
        chunks = self._recursive_split(text, self.separators)
        
        # Add metadata
        for i, chunk in enumerate(chunks):
            chunk['id'] = i
            chunk['strategy'] = 'recursive'
        
        return chunks
    
    def _recursive_split(self, text: str, separators: List[str]) -> List[Dict]:
        """Recursively split text using separators."""
        if not separators or len(text) <= self.chunk_size:
            return [{'text': text, 'start_pos': 0, 'end_pos': len(text)}]
        
        separator = separators[0]
        remaining_separators = separators[1:]
        
        splits = text.split(separator)
        chunks = []
        current_chunk = []
        current_size = 0
        
        for split in splits:
            split_size = len(split)
            
            if current_size + split_size > self.chunk_size and current_chunk:
                # Join and save current chunk
                chunk_text = separator.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'start_pos': 0,
                    'end_pos': len(chunk_text)
                })
                
                # Start new chunk with overlap
                if self.overlap > 0 and current_chunk:
                    overlap_text = current_chunk[-1][-self.overlap:]
                    current_chunk = [overlap_text + split]
                    current_size = len(current_chunk[0])
                else:
                    current_chunk = [split]
                    current_size = split_size
            else:
                current_chunk.append(split)
                current_size += split_size + len(separator)
        
        # Add final chunk
        if current_chunk:
            chunk_text = separator.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'start_pos': 0,
                'end_pos': len(chunk_text)
            })
        
        return chunks


def get_chunking_strategy(strategy_name: str, **kwargs) -> ChunkingStrategy:
    """
    Factory function to get chunking strategy by name.
    
    Args:
        strategy_name: Name of strategy ('fixed', 'markdown', 'recursive')
        **kwargs: Parameters for the strategy
        
    Returns:
        ChunkingStrategy instance
    """
    strategies = {
        'fixed': FixedSizeChunking,
        'fixed_size': FixedSizeChunking,
        'markdown': MarkdownAwareChunking,
        'markdown_aware': MarkdownAwareChunking,
        'recursive': RecursiveChunking
    }
    
    strategy_class = strategies.get(strategy_name.lower())
    if not strategy_class:
        raise ValueError(f"Unknown strategy: {strategy_name}. Available: {list(strategies.keys())}")
    
    return strategy_class(**kwargs)
