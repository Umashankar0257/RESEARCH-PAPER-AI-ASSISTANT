def route_query(query):

    query = query.lower()

    if "key points" in query or "summary" in query:
        return "summary"

    return "qa"
