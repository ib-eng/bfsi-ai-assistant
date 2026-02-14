def is_unsafe(query):
    blocked_keywords = [
        "account balance",
        "exact interest rate",
        "customer data",
        "my bank details",
        "credit card number"
    ]
    
    query_lower = query.lower()
    
    for word in blocked_keywords:
        if word in query_lower:
            return True
    
    return False
