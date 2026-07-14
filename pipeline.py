from agents import build_scrap_agent,build_search_agent,writer_chain,critic_chain

def run_research_pipeline(topic:str)->dict:
    state={}

    #search agent working 
    print("\n"+"="*50)
    print("Search agent is working....")
    print("="*50)

    search_agent=build_search_agent()
    search_results=search_agent.invoke({
        "messages":[("user",f"find recent,reliable and detailed informaion about: {topic}")]
    })

    state['search_results']=search_results['messages'][-1].content

    print("\n search result ",state['search_results'])
    
    #step 2 - reader agent 
    print("Scrap agent is working....")
    print("="*50)
    print("step 2 - Reader agent is scraping top resources ...")
    print("="*50)

    scrap_agent=build_scrap_agent()

    scrap_result=scrap_agent.invoke({
                "messages":[('user',
                     f"based on search result about {topic}, "
                     f"pick the most relevant URL and scrape it for depper content.\n\n"
                     f"Search Results: \n {state['search_results'][:800]}"
                )]
            }) 
    
    state['scraped_content']=scrap_result['messages'][-1].content
    print("scraped content: ", state["scraped_content"])

    #step 3 - writer chain 

    print("step 3 - Writer is drafting the report ..")
    print("="*50)

    # combined_research=

    reasearched_combined=(
        f"search result: \n {state['search_results']}\n\n"
        f"Detailed scraped content: \n {state['scraped_content']}"
        )

    state['report']=writer_chain.invoke({
        "topic": topic,
        "research":reasearched_combined
    })

    print("\n final report: ",state['report'])

    # critc report

    print("crictic report....")
    print("="*50)
    
    state['feedback']=critic_chain.invoke({
        'report':state["report"]
    })

    print('\n critic report: ',state["feedback"])

    return state

if __name__=="__main__":
    topic=input('\n Enter the research topic: ')
    run_research_pipeline(topic)



