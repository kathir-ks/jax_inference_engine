# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Python-based web indexing and search engine project that processes HTML documents and creates searchable indexes using TF-IDF scoring. The system appears to crawl web content, parse HTML documents, and store processed data in MongoDB.

## Architecture

### Core Components

- **Indexer Module** (`Indexer/indexer.py`): Main component that processes HTML documents and calculates TF-IDF scores for search indexing
- **Text Processing**: Uses NLTK for text preprocessing including stemming and stopword removal
- **Data Storage**: MongoDB for storing processed document indexes
- **HTML Parsing**: BeautifulSoup for parsing HTML content and extracting text from various tags

### Document Processing Pipeline

1. **HTML Document Discovery**: Scans directories for HTML files
2. **Content Extraction**: Parses HTML using BeautifulSoup with tag-based priority system
3. **Text Preprocessing**: Tokenization, stemming, and stopword removal using NLTK
4. **Index Generation**: Creates inverted index with TF-IDF scoring
5. **Database Storage**: Stores processed data in MongoDB collections

### Tag Priority System

The indexer uses a hierarchical tag priority system for content weighting:
- `title`: Priority 1 (highest)
- `h1`: Priority 2
- `h2`: Priority 3
- `h3`: Priority 4
- `h4`: Priority 5
- `h5`: Priority 6
- `h6`: Priority 7
- `p`: Priority 8
- `div`: Priority 9
- `span`: Priority 10 (lowest)

## Dependencies

Based on the indexer code, this project requires:
- `pymongo`: MongoDB database connectivity
- `beautifulsoup4`: HTML parsing
- `nltk`: Natural language processing (stemming, stopwords)
- `re`: Regular expressions (built-in)
- `math`: Mathematical operations (built-in)
- `os`: File system operations (built-in)

## Database Configuration

- **MongoDB Connection**: `mongodb://localhost:27017/`
- **Database Name**: `newWebIndex`
- **Collection Name**: `newIndexCollection`

## Data Sources

The indexer expects HTML documents to be stored in:
- Base directory: `C:\Users\HP\crawler-bucket\Folder_1`
- Structure: Subdirectories containing HTML files
- File types: `.html` and `.htm` files

## Development Notes

- The project appears to be in early development stages with only the indexer module committed
- No specific build, test, or lint commands have been configured yet
- The codebase uses Python 3 with standard data science and web scraping libraries
- Error handling is implemented for file processing operations
- The system processes documents sequentially and stores results in MongoDB

## Current State

The repository contains only the indexer module in the git history. The working directory is currently empty, suggesting this may be a fresh checkout or the project structure is being reorganized.