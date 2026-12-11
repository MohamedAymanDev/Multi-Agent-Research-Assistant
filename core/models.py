"""Pydantic models used by the Research Assistant"""

#imporrt
from typing import Literal
from pydantic import BaseModel , Field , ConfigDict

ResearchDepth = Literal["basic", "standard", "deep"]

class ResearchInput(BaseModel):
    """What the user asks for . Validated before workflow started"""
    model_congig = ConfigDict(str_strip_whitespace=True)
    topic: str = Field(min_length=1,max_length=200)
    max_search_results: int = Field(default=5,ge=1,le=10)
    reserach_depth : ResearchDepth='standard'
    

class ResearchSource(BaseModel):
    """One web page returned by the search tool."""    
    title:str
    url:str
    content:str
    sourc_type:str='web'
    

class ResearchFinding(BaseModel):
    """One important fact extracted from the sources.""" 
    findding:str
    explantion:str
    sourc_urls:list[str]=Field(default_factory=list)   
    
    
   
   
class ResearchFindings(BaseModel):
    """Wrapper so thye LLM can return a list of findings as structured output."""   
    findings:list[ResearchFinding]=Field(default_factory=list)


class ResearchAnalysis(BaseModel):
    """The Analysis Agent's output."""
    
    key_insights: list[str] = Field(default_factory=list)
    advantages: list[str] = Field(default_factory=list)
    disadvantages: list[str] = Field(default_factory=list)
    challenges: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)
    
    
class ResearchReport(BaseModel):
    """The final report written by the Writer Agent."""    
    title:str
    executive_summary:str
    introuduction:str
    reserarch_findings:list[str] =Field(default_factory=list)
    detailed_analysis:str
    advantages:list[str]=Field(default_factory=list)
    disadvantages:list[str]=Field(default_factory=list)
    challenges: list[str]=Field(default_factory=list)
    future_opportunities: list[str] = Field(default_factory=list)
    conclusion:str
    references:list[str]=Field(default_factory=list)
    def to_markdown(self) -> str:
        """Render the report as Markdown (used by the CLI and the download button)."""

        def bullets(items: list[str]) -> str:
            return "\n".join(f"- {item}" for item in items) or "_None reported._"

        references = "\n".join(self.references) or "_No references._"
        return (
            f"# {self.title}\n\n"
            f"## Executive Summary\n{self.executive_summary}\n\n"
            f"## Introduction\n{self.introduction}\n\n"
            f"## Research Findings\n{bullets(self.research_findings)}\n\n"
            f"## Detailed Analysis\n{self.detailed_analysis}\n\n"
            f"## Advantages\n{bullets(self.advantages)}\n\n"
            f"## Disadvantages\n{bullets(self.disadvantages)}\n\n"
            f"## Challenges\n{bullets(self.challenges)}\n\n"
            f"## Future Opportunities\n{bullets(self.future_opportunities)}\n\n"
            f"## Conclusion\n{self.conclusion}\n\n"
            f"## References\n{references}\n"
        )       