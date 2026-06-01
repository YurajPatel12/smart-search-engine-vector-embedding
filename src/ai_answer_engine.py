import os

# Try to import optional dependencies
try:
    from dotenv import load_dotenv
    DOTENV_AVAILABLE = True
except ImportError:
    DOTENV_AVAILABLE = False
    def load_dotenv():
        pass

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

# Load environment variables from .env file if available
if DOTENV_AVAILABLE:
    env_path = os.path.join(os.path.dirname(__file__), '..', '.env')
    load_dotenv(dotenv_path=env_path)

def load_gemini_api_key():
    """Load Gemini API key from .env file."""
    api_key = os.getenv("GEMINI_API_KEY")
    return api_key

def get_gemini_status():
    """
    Check if Gemini API is properly configured.
    
    Returns:
        Dictionary with 'available' and optional 'error' keys
    """
    if not DOTENV_AVAILABLE:
        return {
            'available': False,
            'error': 'python-dotenv is not installed. Run: pip install python-dotenv'
        }
    
    if not GENAI_AVAILABLE:
        return {
            'available': False,
            'error': 'google-generativeai is not installed. Run: pip install google-generativeai'
        }
    
    api_key = load_gemini_api_key()
    if not api_key:
        return {
            'available': False,
            'error': 'Gemini API key not found. Please add GEMINI_API_KEY to your .env file.'
        }
    
    return {
        'available': True,
        'api_key': api_key
    }

def configure_gemini_model():
    """Configure and return a Gemini model instance."""
    status = get_gemini_status()
    if not status['available']:
        return None
    
    api_key = status.get('api_key')
    if not api_key:
        return None
    
    try:
        genai.configure(api_key=api_key)
        preferred_models = [
            "models/gemini-flash-lite-latest",
            "models/gemini-2.5-flash-lite",
            "models/gemini-3.1-flash-lite-preview",
            "models/gemini-pro-latest",
            "models/gemini-3.1-pro-preview",
            "models/gemini-3-pro-preview"
        ]
        for model_name in preferred_models:
            try:
                return genai.GenerativeModel(model_name)
            except Exception:
                continue

        # Fallback: use the first available model that supports generateContent
        try:
            for model in genai.list_models():
                supported = getattr(model, 'supported_generation_methods', [])
                if supported and 'generateContent' in supported:
                    return genai.GenerativeModel(model.name)
        except Exception:
            pass

        return None
    except Exception:
        return None

def is_context_relevant(top_score, threshold=0.35):
    """
    Check if the top similarity score is relevant enough.
    
    Args:
        top_score: The highest similarity score from semantic search
        threshold: Minimum score to consider relevant (default 0.35)
    
    Returns:
        True if score >= threshold, False otherwise
    """
    return top_score >= threshold

def build_ai_prompt(user_query, retrieved_results):
    """
    Build a prompt for the AI model with query and retrieved context.
    
    Args:
        user_query: The user's original question
        retrieved_results: List of retrieved documents with title, category, content
    
    Returns:
        A formatted prompt string for the AI model
    """
    context = ""
    for idx, result in enumerate(retrieved_results, 1):
        context += f"\nDocument {idx}:\n"
        context += f"Title: {result['title']}\n"
        context += f"Category: {result['category']}\n"
        context += f"Content: {result['content']}\n"
        context += "---\n"
    
    prompt = f"""You are an AI assistant inside a smart search engine. First use the retrieved document context if it is relevant. If the context is not relevant or does not contain the answer, answer using your general knowledge. If web search grounding is available, use it for general questions. Do not force irrelevant dataset content into the answer. Do not invent private personal details such as the user's age, identity, address, or account information. If the user asks for personal information that has not been provided, clearly say you do not know.

User Question: {user_query}

Retrieved Documents:
{context}

Please provide a clear and concise answer based primarily on the documents above when they are relevant. If the documents are not relevant or do not contain the information, answer from your general knowledge and, if available, web-grounded sources. If the question requests private personal information not provided, say you do not know.
"""
    
    return prompt

def generate_ai_answer(user_query, retrieved_results, top_score, threshold=0.35):
    """
    Generate an AI answer using Gemini API.
    
    Args:
        user_query: The user's question
        retrieved_results: List of retrieved documents
        top_score: The highest similarity score from semantic search
        threshold: Minimum score to consider relevant (default 0.35)
    
    Returns:
        Dictionary with 'success', 'answer', and optional 'error' keys
    """
    # Check API availability first
    status = get_gemini_status()
    if not status['available']:
        return {
            'success': False,
            'error': status.get('error', 'Gemini API is not available.'),
            'source': 'none'
        }

    # Configure model (returns None on failure)
    model = configure_gemini_model()
    if not model:
        return {
            'success': False,
            'error': 'Failed to configure Gemini model. Check your API key and installation.',
            'source': 'none'
        }

    # If context is relevant enough, ask Gemini to answer using the retrieved documents
    try:
        if is_context_relevant(top_score, threshold):
            prompt = build_ai_prompt(user_query, retrieved_results)
            try:
                response = model.generate_content(prompt)
            except Exception:
                # fallback to a plain generate call if API surface differs
                response = model.generate_content(prompt)

            if not response or not getattr(response, 'text', None):
                return {'success': False, 'error': 'No response from Gemini API.', 'source': 'local+gemini'}

            return {
                'success': True,
                'answer': response.text,
                'source': 'local+gemini',
                'is_low_relevance': False
            }

        # Context not relevant: generate a general answer using Gemini (and web grounding if possible)
        general_prompt = f"""You are an AI assistant. The user asked: {user_query}
Answer using your general knowledge. If web search grounding is available, use it to provide up-to-date information. Do not invent private personal details such as the user's age, identity, address, or account information. If the user asks for personal information that has not been provided, clearly say you do not know."""

        # Try to request web grounding if supported by the SDK — include in prompt and attempt call
        try:
            response = model.generate_content(general_prompt)
        except Exception:
            # If any error, try a second time without special options
            try:
                response = model.generate_content(general_prompt)
            except Exception as e:
                return {'success': False, 'error': f'Error calling Gemini: {e}', 'source': 'gemini_general'}

        if not response or not getattr(response, 'text', None):
            return {'success': False, 'error': 'No response from Gemini API.', 'source': 'gemini_general'}

        return {
            'success': True,
            'answer': response.text,
            'source': 'gemini_general',
            'is_low_relevance': True
        }

    except Exception as e:
        return {
            'success': False,
            'error': f'Error generating answer: {str(e)}',
            'source': 'none'
        }
