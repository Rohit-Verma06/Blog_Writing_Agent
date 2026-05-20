from langgraph.graph import StateGraph , START ,END
from langchain_openai import ChatOpenAI
from typing import TypedDict , List , Literal , Optional ,Annotated
from langgraph.types import Send
from pydantic import BaseModel , Field , ConfigDict
import operator
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path
import re
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
load_dotenv()
model = ChatOpenAI(model = "gpt-4o-mini" , max_completion_tokens=8000, temperature=0.4)

class Task(BaseModel):
    model_config = ConfigDict(extra='ignore')
    id : int
    title : str
    goal : str = Field(description= "One sentence describing what the reader should be able to do/understand after reading this section.")
    bullets : List[str] = Field(min_length=3 , max_length=6, description="3-6 concrete, non-overlapping subpoints to cover in this section.")
    target_words : int =Field(description="Target word count for this section(120-550).")

    tags : List[str] = Field(default_factory=list)
    requires_research : bool = False
    requires_citations : bool = False
    requires_code : bool  = False


class Plan(BaseModel):
    model_config = ConfigDict(extra='ignore')
    blog_title : str 
    audience : str
    tone : str
    blog_kind : Literal["explainer" , "tutorial" , "news_roundup" , "comparison" , "system_design"] = "explainer"
    constraints : List[str] =Field(default_factory=list)
    tasks : List[Task]
structured_plan_model = model.with_structured_output(Plan)


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra='ignore')
    title : str
    url : str
    published_at : Optional[str] = None 
    snippet  : Optional[str] = None
    source : Optional[str] = None


class RouterDecision(BaseModel):
    model_config = ConfigDict(extra='ignore')
    needs_research : bool 
    mode : Literal["Closed_book", "Hybrid" , "Open_book"]
    queries : List[str]
structured_router_model = model.with_structured_output(RouterDecision)


class EvidencePack(BaseModel):
    model_config = ConfigDict(extra='ignore')
    evidence : List[EvidenceItem] = Field(default_factory=list)
structured_evidence_model = model.with_structured_output(EvidencePack)


class Imagespec(BaseModel):
    placeholder : str = Field(description= "e.g. [[IMAGE_1]]")
    filename : str = Field(description= "Save under images/ e.g. qkv_flow.png")
    alt : str 
    caption : str
    prompt  :str = Field(description= "Prompt to send to the image model.")
    size : Literal['1024x1024' , '1024x1536' , '1536x1024'] = '1024x1024'
    quality : Literal['low' , 'medium' , 'high'] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders : str
    images : List[Imagespec] = Field(default_factory=list)


structured_image_decide_model = model.with_structured_output(schema=GlobalImagePlan)


class blog_state(TypedDict):
    topic : str
    mode : str
    needs_research : bool
    queries : List[str]
    evidence : List[EvidenceItem]
    plan : Optional[Plan]
    final_str : str
    sections : Annotated[List[tuple[int , str]] , operator.add]
    merged_md  : str
    md_with_placeholders : str
    image_specs : List[dict]


ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false):
  Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
- hybrid (needs_research=true):
  Mostly evergreen but needs up-to-date examples/tools/models to be useful.
- open_book (needs_research=true):
  Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

If needs_research=true:
- Output 3-10 high-signal queries.
- Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
- If user asked for "last week/this week/latest", reflect that constraint IN THE QUERIES."""
def router(state : blog_state)->dict:
    topic = state["topic"]
    template = ChatPromptTemplate([
        ("system" , ROUTER_SYSTEM),
        ("human" , "Topic -> {topic}")
    ])
    prompt = template.invoke({"topic" : topic})
    output = structured_router_model.invoke(prompt)
    return {"mode" : output.mode , "queries" : output.queries , "needs_research" : output.needs_research}


def router_check_condition(state : blog_state) -> Literal["Research" , "Orchestrator"]:
    return "Research" if state["needs_research"] else "Orchestrator"


def tavily_search(query , max_results)->dict:
    tool = TavilySearchResults(max_results=max_results)
    output = tool.invoke({"query" : query})

    normalized : List[dict] = []
    for el in output:
        normalized.append({
            "title" : el.get("title" , ""),
            "url" : el.get("url", ""),
            "published_at" : el.get("published_data") or el.get("published_at") or "",
            "snippet" : el.get("content") or el.get("snippet") or "" ,
            "source" : el.get("source")
        })
    return normalized

RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated list of EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD. 
  If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL."""
def research(state : blog_state)->dict:
    queries = state.get("queries" , [])
    max_results = 3
    raw_results : List[dict] = []

    for query in queries:
        raw_results.extend(tavily_search(query , max_results)[:16])
    
    if not raw_results:
        return {"evidence" : []}
    
    template = ChatPromptTemplate([
        ("system" , RESEARCH_SYSTEM),
        ("human" , "Raw_results -> {raw_results}")
    ])
    prompt = template.invoke({"raw_results" : raw_results})
    output = structured_evidence_model.invoke(prompt)
    dedup = {}
    for el in output.evidence:
        if el.url:
            dedup[el.url] = el

    return {"evidence" : list(dedup.values())}


ORCHESTRATOR_SYSTEM = """You are a senior technical writer and developer advocate.
Your job is to produce a highly actionable outline for a technical blog post.

Hard requirements:
- Create 5-9 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) goal (1 sentence)
  2) 3-6 bullets that are concrete, specific, and non-overlapping
  3) target word count (120-550)

Quality bar:
- Assume the reader is a developer; use correct terminology.
- Bullets must be actionable: build/compare/measure/verify/debug.
- Ensure the overall plan includes at least 2 of these somewhere:
  * minimal code sketch / MWE (set requires_code=True for that section)
  * edge cases / failure modes
  * performance/cost considerations
  * security/privacy considerations (if relevant)
  * debugging/observability tips

Grounding rules:
- Mode closed_book: keep it evergreen; do not depend on evidence.
- Mode hybrid:
  - Use evidence for up-to-date examples (models/tools/releases) in bullets.
  - Mark sections using fresh info as requires_research=True and requires_citations=True.
- Mode open_book:
  - Set blog_kind = "news_roundup".
  - Every section is about summarizing events + implications.
  - DO NOT include tutorial/how-to sections unless user explicitly asked for that.
  - If evidence is empty or insufficient, create a plan that transparently says "insufficient sources"
    and includes only what can be supported.

Output must strictly match the Plan schema."""
def orchestrator(state : blog_state)->dict:
    mode = state.get("mode" , "closed_book")
    topic = state["topic"]
    Evidences = [e.model_dump() for e in state.get("evidence" , [])]
    template = ChatPromptTemplate([
        ("system" , ORCHESTRATOR_SYSTEM),
        ("human", "Topic -> {topic} \n Mode -> {mode} \n Evidences (Only use for fresh claims; may be empty) : \n {Evidences}")
    ])
    prompt = template.invoke({"topic" : topic , "mode" : mode , "Evidences" : Evidences})
    output = structured_plan_model.invoke(prompt)
    return {"plan" : output}


def fanout(state : blog_state):
    return [Send("Worker" , {"Task" : task , "Topic" : state["topic"] ,"mode" : state["mode"], "Plan" : state["plan"] , "evidences" : [e.model_dump() for e in state.get("evidence" , [])]}) for task in state["plan"].tasks]

WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order.
- NO BRIEF SUMMARIES AND NO ELLIPSES. You are forbidden from using "..." or cutting a sentence short. You must write complete, exhaustive paragraphs.
- You MUST write at least 300 words per section. 
- ABSOLUTELY NO IMAGES: Do not include any <img> tags, markdown image links, or placeholders. 
- Output ONLY the section content in Markdown.

Scope guard:
- If blog_kind == "news_roundup": do NOT turn this into a tutorial. Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book or requires_citations == true:
  - Do NOT introduce specific claims unless supported by Evidence URLs. 
  - Cite sources as a Markdown link: ([Source](URL)).

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Use bold text for key terms.
- Avoid fluff/marketing. Be precise, deep, and implementation-oriented."""
async def worker(payload : dict)->dict:
    task = payload["Task"]
    topic = payload["Topic"]
    plan = payload["Plan"]
    evidence = payload["evidences"]
    evidence_text = ""
    if evidence:
          evidence_text = "\n".join(
              f"URL : {e['url']} \n SOURCE: {e['source']}\n  Published_at : {e['published_at'] or 'data-unknown'}\nINFO: {e['snippet'][:500]}..." 
              for e in evidence[:4] # 4 is the sweet spot for Groq TPM
          )
    else:
          evidence_text = "No evidence provided."
        

    mode = payload.get("mode" , "closed_book")
    bullets = task.bullets
    template = ChatPromptTemplate([
        ("system" , WORKER_SYSTEM),
        ("human" , 
         f"Blog title: {plan.blog_title}\n"
            f"Audience: {plan.audience}\n"
            f"Tone: {plan.tone}\n"
            f"Blog kind: {plan.blog_kind}\n"
            f"Constraints: {plan.constraints}\n"
            f"Topic: {topic}\n"
            f"Mode: {mode}\n\n"
            f"Section title: {task.title}\n"
            f"Goal: {task.goal}\n"
            f"Target words: {task.target_words}\n"
            f"Tags: {task.tags}\n"
            f"requires_research: {task.requires_research}\n"
            f"requires_citations: {task.requires_citations}\n"
            f"requires_code: {task.requires_code}\n"
            f"Bullets: {bullets}\n\n"
            f"Evidence (ONLY use these URLs when citing):\n{evidence_text}\n")
    ])
    prompt = template.invoke({})
    output = await model.ainvoke(prompt)
    return {"sections" : [output.content.strip()]}


def merge_content(state : blog_state)->dict:
    sections = state["sections"]
    body = "\n\n".join(section.strip() for section in sections)
    title = state["plan"].blog_title
    final_merged = f"# {title}\n\n{body}"
    return {"merged_md" : final_merged}


DECIDE_IMAGES_SYSTEM = """You are an expert technical editor and art director.
Decide where images, diagrams, or conceptual illustrations are needed for THIS blog.

Rules:
- You MUST propose between 1 and 3 images for the blog post.
- Insert placeholders exactly: [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]] in the markdown.
- For technical sections, propose architecture diagrams or flowcharts.
- For future-looking or conceptual sections, propose high-quality conceptual illustrations (e.g., "A futuristic UI design", "An abstract representation of neural networks").
- Return strictly GlobalImagePlan.
"""
def decide_images(state : blog_state)->dict:
    merged_md = state['merged_md']
    template = ChatPromptTemplate([
        ("system" , DECIDE_IMAGES_SYSTEM),
        ("human" , "Topic -> {topic} \n Blog_kind -> {blog_kind} \n Insert placeholders and propose image prompts\n\n {merged_md}")
    ])
    prompt = template.invoke({"topic" : state["topic"] , "blog_kind" : state['plan'].blog_kind , "merged_md" : merged_md})
    output = structured_image_decide_model.invoke(prompt)
    return {"md_with_placeholders" : output.md_with_placeholders , "image_specs" : [image.model_dump() for image in output.images]}



import os
import requests
from openai import OpenAI
from dotenv import load_dotenv
import asyncio
import urllib.parse
import httpx

async def _generate_image_bytes(prompt: str) -> bytes:
    """Generates images instantly using Pollinations, with built-in retries."""
    print(f"Generating via Pollinations for prompt: {prompt[:50]}...")
    
    safe_prompt = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{safe_prompt}?width=1024&height=1024&nologo=true"
    
    # Try up to 3 times to get the image
    max_retries = 3
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(url, timeout=30.0)
            
            if response.status_code == 200:
                return response.content # Success! Return the image.
            else:
                print(f"Pollinations attempt {attempt + 1} failed with status {response.status_code}")
                
        except Exception as e:
            print(f"Pollinations attempt {attempt + 1} threw an error: {e}")
        
        # If it failed, wait 2 seconds before trying again
        if attempt < max_retries - 1:
            await asyncio.sleep(2)
            
    # If all 3 attempts fail, raise the error so the fallback text handles it
    raise RuntimeError("Pollinations image generation failed after 3 attempts.")

async def generate_and_place_images(state : blog_state)->dict:
    image_specs = state.get('image_specs' , [])
    
    # Safely get the markdown. If the LLM failed to return it in the JSON, fallback to merged_md.
    md = state.get('md_with_placeholders')
    if not md or len(md) < 50:
        md = state['merged_md']
    
    md = re.sub(r'!\[.*?\]\(.*?\)', '', md)

    if not image_specs:
        blog_title = state["plan"].blog_title
        safe_title = re.sub(r'[\\/*?:"<>|]', "", blog_title)
        filename = safe_title.replace(" ", "_") + ".md"
        path = Path(filename)
        path.write_text(md , encoding="utf-8")
        return {"final_str" : md}
    
    images_dir = Path("images")
    images_dir.mkdir(exist_ok=True)            

    for image in image_specs:
        prompt = image["prompt"]
        placeholder = image["placeholder"]
        raw_filename = image["filename"]
        clean_filename = Path(raw_filename).name
        out_path = images_dir/clean_filename
        
        if not out_path.exists():
            try:
                img_bytes = await _generate_image_bytes(prompt)
                out_path.write_bytes(img_bytes)
                
                # Format the markdown image string
                img_md = f"\n\n![{image['alt']}](images/{clean_filename})\n*{image.get('caption', '')}*\n\n"
                
                # THE FIX: Check if the lazy LLM actually placed the placeholder
                if placeholder in md:
                    md = md.replace(placeholder , img_md)
                else:
                    print(f"Warning: {placeholder} not found. Injecting image under main title.")
                    # Fallback: Split at the first newline to put the image right under the H1 title
                    parts = md.split('\n', 1)
                    if len(parts) > 1:
                        md = parts[0] + img_md + parts[1]
                    else:
                        md = img_md + md
                        
            except Exception as e:
                replace = (
                    f"\n\n**[Image generation failed]** {image.get('caption' , '')}\n"
                    f"**ALT** {image.get('alt' , '')}\n"
                    f"**Prompt** {prompt}\n"
                    f"**Error** {e}\n\n"
                )
                if placeholder in md:
                    md = md.replace(placeholder , replace)
                else:
                    md = replace + md
    # Clean up any leftover placeholders the LLM forgot to process
    md = re.sub(r'\[\[IMAGE_\d+\]\]', '', md)
    blog_title = state["plan"].blog_title
    safe_title = re.sub(r'[\\/*?:"<>|]', "", blog_title)
    filename = safe_title.replace(" ", "_") + ".md"
    path = Path(filename)
    path.write_text(md, encoding="utf-8")
    return {"final_str" : md}

reducer_graph = StateGraph(blog_state)
reducer_graph.add_node("merge_content",merge_content)
reducer_graph.add_node("decide_images",decide_images)
reducer_graph.add_node("generate_and_place_images",generate_and_place_images)
reducer_graph.add_edge(START , "merge_content")
reducer_graph.add_edge("merge_content" , "decide_images")
reducer_graph.add_edge("decide_images" , "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images" , END)
reducer = reducer_graph.compile()
reducer


graph = StateGraph(blog_state)
graph.add_node("Router" , router)
graph.add_node("Research" , research)
graph.add_node("Orchestrator" , orchestrator)
graph.add_node("Worker" , worker)
graph.add_node("Reducer" , reducer)
graph.add_edge(START , "Router")
graph.add_conditional_edges("Router" , router_check_condition)
graph.add_edge("Research" , "Orchestrator")
graph.add_conditional_edges("Orchestrator" , fanout , ["Worker"])
graph.add_edge("Worker" , "Reducer")
graph.add_edge("Reducer"  ,END)
chatbot = graph.compile()
chatbot


app = FastAPI()
Path("images").mkdir(exist_ok=True)
app.mount("/images" , StaticFiles(directory="images") , name="images")


class BlogRequest(BaseModel):
    topic : str
@app.post("/chat")
async def  generate_blog(request : BlogRequest):
    output = await chatbot.ainvoke({"topic" : request.topic})
    final_markdown = output.get("final_str" , "Sorry I could not generate the required blog")
    final_markdown = final_markdown.replace("](images/", "](http://127.0.0.1:8000/images/")
    return {"message" : final_markdown}



