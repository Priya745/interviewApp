from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os
import re

# LangChain Imports
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain

# Web Search
from duckduckgo_search import DDGS

from dotenv import load_dotenv

app = Flask(__name__)

load_dotenv()

# =========================
# UPLOAD FOLDER
# =========================

UPLOAD_FOLDER = 'uploads'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# =========================
# API KEY
# =========================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# =========================
# WEB SEARCH FUNCTION
# =========================

def get_links(topic):

    results = []

    try:

        with DDGS() as ddgs:

            search_results = ddgs.text(
                f"{topic} official documentation tutorial interview preparation",
                max_results=2
            )

            for r in search_results:

                results.append({

                    "title": r["title"],

                    "url": r["href"]

                })

    except:
        pass

    return results

# =========================
# HOME ROUTE
# =========================

@app.route('/', methods=['GET', 'POST'])

def home():

    questions_data = []

    error = None

    if request.method == 'POST':

        try:

            # =========================
            # FORM DATA
            # =========================

            file = request.files['resume']

            focus_topics = request.form['focus_topics']

            avoid_topics = request.form['avoid_topics']

            difficulty = request.form['difficulty']

            question_count = request.form['question_count']

            # =========================
            # SAVE FILE
            # =========================

            filename = secure_filename(file.filename)

            filepath = os.path.join(
                app.config['UPLOAD_FOLDER'],
                filename
            )

            file.save(filepath)

            # =========================
            # LOAD PDF
            # =========================

            loader = PyPDFLoader(filepath)

            documents = loader.load()

            # =========================
            # SPLIT DOCUMENT
            # =========================

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=100
            )

            docs = splitter.split_documents(documents)

            # =========================
            # EMBEDDINGS
            # =========================

            embeddings = HuggingFaceEmbeddings(
                model_name='sentence-transformers/all-MiniLM-L6-v2'
            )

            # =========================
            # VECTOR STORE
            # =========================

            vector_store = FAISS.from_documents(
                docs,
                embeddings
            )

            # =========================
            # SEARCH DOCUMENTS
            # =========================

            matched_docs = vector_store.similarity_search(
                "Interview questions from resume"
            )

            # =========================
            # GEMINI MODEL
            # =========================

            llm = ChatGoogleGenerativeAI(
                model='gemini-2.5-flash',
                temperature=0.7
            )

            # =========================
            # SINGLE OPTIMIZED PROMPT
            # =========================

            query = f"""
            You are an AI Interview Preparation Assistant.

            Generate exactly {question_count}
            interview questions from the resume.

            Focus MORE on:
            {focus_topics}

            Focus LESS on:
            {avoid_topics}

            Difficulty:
            {difficulty}

            For EACH question provide:

            1. Interview Question
            2. Preparation Tips
            3. Important Topics To Study

            Rules:
            - Use ONLY resume information
            - Do NOT invent fake experience
            - Do NOT generate answers
            - Keep tips concise
            - Include project questions
            - Include technical questions
            - Include skill-based questions

            STRICT FORMAT:

            Question: <question>

            Preparation Tips:
            - point 1
            - point 2

            Topics:
            topic1, topic2, topic3

            ====================================
            """

            # =========================
            # QA CHAIN
            # =========================

            chain = load_qa_chain(
                llm,
                chain_type='stuff'
            )

            response = chain.run(
                input_documents=matched_docs,
                question=query
            )

            # =========================
            # PARSE RESPONSE
            # =========================

            sections = response.split("Question:")

            for section in sections:

                section = section.strip()

                if not section:
                    continue

                # ---------------------
                # QUESTION
                # ---------------------

                question_match = re.search(
                    r'^(.*?)Preparation Tips:',
                    section,
                    re.DOTALL
                )

                # ---------------------
                # TIPS
                # ---------------------

                tips_match = re.search(
                    r'Preparation Tips:(.*?)Topics:',
                    section,
                    re.DOTALL
                )

                # ---------------------
                # TOPICS
                # ---------------------

                topics_match = re.search(
                    r'Topics:(.*)',
                    section,
                    re.DOTALL
                )

                if not question_match:
                    continue

                question = question_match.group(1).strip()

                tips = ""

                topics = []

                if tips_match:

                    tips = tips_match.group(1).strip()

                if topics_match:

                    topics_text = topics_match.group(1).strip()

                    topics = [
                        t.strip()
                        for t in topics_text.split(',')
                    ]

                # ---------------------
                # WEB SEARCH
                # ---------------------

                resources = []

                for topic in topics:

                    if topic:

                        links = get_links(topic)

                        resources.extend(links)

                # ---------------------
                # REMOVE DUPLICATES
                # ---------------------

                unique_resources = []

                seen_urls = set()

                for resource in resources:

                    if resource['url'] not in seen_urls:

                        seen_urls.add(resource['url'])

                        unique_resources.append(resource)

                # ---------------------
                # STORE DATA
                # ---------------------

                questions_data.append({

                    'question': question,

                    'tips': tips,

                    'resources': unique_resources[:5]

                })

        except Exception as e:

            error = str(e)

    return render_template(

        'index.html',

        questions_data=questions_data,

        error=error
    )

# =========================
# MAIN
# =========================

if __name__ == '__main__':

    app.run(debug=True)