"""External tools: web serach with Tavily , plus small helpers for cleaning results."""

#imporrt
from typing import Literal
from langchain_core.tools import tool
from tavily import TavilyClient

from core.models import ResearchDepth ,ResearchSource
from infra.config import get_settings

MAX_CONTENT_CHARS = 800

QUERY_TEMPLATES: dict[str,list[str]]={
    'basic':['{topic}'],
    'standard':["{topic}",'{topic }advantages and challenges'],
    'deep':[
        "{topic}",
        '{topic}advantages and challenges',
        '{topic} latest trends and future outlook'
    ],
}

class SearchError(Exception):
    """Raised when web searach can not complete."""
    
#search query
def build_search_queries(topic:str,depth:ResearchDepth)->list[str]:
    """Retuen the search queries for a topic. deeper research runs more queries."""
    return [template.format(topic=topic) for template in QUERY_TEMPLATES[depth]]


#Remove Duplicated source
def remove_duplicated_source(sources:list[ResearchSource])-> list[ResearchSource]:
    """keep only the first source for each URL."""
    seen:set[str]=set()
    unique: list[ResearchSource]=[]
    
    for source in sources:
        key = source.url.strip().rstrip("/").lower()
        if key not in seen:
            seen.add(key)
            unique.append(source)
    return unique        

def clean_results(raw_results:list[dict],max_results:int)-> list[ResearchSource]:
    """Turn raw Tavily results int research objects (no URL , no source)."""
    sources: list[ResearchSource]=[]
    
    for item in raw_results:
        url = (item.get("url") or "").strip()
        
        if not url:
            continue
        sources.append(
            ResearchSource(
                title=(item.get("title") or url).strip(),
                url=url,
                content=(item.get("content" or "")).strip()[:MAX_CONTENT_CHARS],
            )
        )
    return remove_duplicated_source(sources)[:max_results]

@tool
def search_web(
    query:str,
    max_results:int=5,
    search_depth:Literal['basic','advanced']='basic'
) -> list[dict]:
    """Search the web wit Tavily. Retuens a list of {title,url,content,source_type}."""
    settings = get_settings()
    api_key = settings.tavily_api_key
    
    if not api_key:
        raise SearchError("TAVILY_API_KEY is missing. Add it to your .env file")
    try :
        client= TavilyClient(api_key=api_key)
        response = client.search(query=query,max_results=max_results,search_depth=search_depth)
    except Exception as error:
        reason = str(error).replace(api_key,'***')[:200]
        raise SearchError(f"Tavily search failed({type(error).__name__})") from error    
    sources = clean_results(response.get("results", []), max_results)
    if not sources:
        raise SearchError(f"No search results found for: {query}")
    return [source.model_dump() for source in sources]
