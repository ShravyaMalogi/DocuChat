<div align="center">

# 📄 DocuChat

**Ask questions about your PDFs and get answers with page-level source citations.**

Built with Streamlit, Google Gemini, and ChromaDB.

</div>

## ✨ Features

- Upload and index multiple PDF documents.
- Ask questions in natural language.
- Retrieve relevant passages using semantic search.
- Get AI-generated answers grounded in your documents.
- View source excerpts, filenames, and page numbers.
- Select, remove, or reset indexed documents.
- Continue conversations with recent chat context.

## 🖼️ Application Showcase

<div align="center">
  
| PDF Upload | Chat Interface |
|:---:|:---:|
| ![PDF Upload](screenshots/docuchat-upload.png) | ![Chat Interface](screenshots/docuchat-chat.png) |

</div>


## ⚙️ How It Works

PDFs are processed into text chunks, converted into embeddings, and stored in ChromaDB. When a question is asked, DocuChat retrieves relevant passages and sends them to Gemini to generate a grounded, streamed response with source references.

## 🧰 Tech Stack

`Python` · `Streamlit` · `Google Gemini` · `ChromaDB` · `pypdf`

<br>
<br>

<div align="center">

*Making information in documents easier to find.*

</div>
