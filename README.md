# rca_capa_pharma_azure_services

this is a demo using azure services for creating a tool for possible rca and capa for pharma event. The dummy documents are in pdf format.
There's a rag system in place so that all the possible generated RCA and CAPA has a knowledge comprising of BMRs, APQRs and SOPs.
Please note that no previous investigation reports are being considered as part of knowledge base. 
The front end has two pages - data summary - where the tables are extracted from pdf documents and 
                            - RCA CAPA page - where the generated possible RCA and CAPA gets displayed.
an .env file needs to be created consisting of endpoint and keys for LLM as well as embedding models
