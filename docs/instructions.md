Download the dataset from 'data\raw\data.txt'
Create and EC2 instance > docker container > mcr.microsoft.com/mssql/server:2022-latest
Spin up the Legacy MSSQL Server

docker run -e "ACCEPT_EULA=Y" -e "MSSQL_SA_PASSWORD=FdeEnterprisePass123!" -p 1433:1433 --name legacy-mssql -d mcr.microsoft.com/mssql/server:2022-latest

# or multi-line in windows 
docker run -e "ACCEPT_EULA=Y" -e "MSSQL_SA_PASSWORD=FdeEnterprisePass123!" ^
   -p 1433:1433 --name legacy-mssql ^
   -d mcr.microsoft.com/mssql/server:2022-latest

# or multi-line unix
docker run -e "ACCEPT_EULA=Y" -e "MSSQL_SA_PASSWORD=FdeEnterprisePass123!" \
   -p 1433:1433 --name legacy-mssql \
   -d mcr.microsoft.com/mssql/server:2022-latest

# or multi-line with volume inside EC2
docker run -v mssql_data:/var/opt/mssql \
  -e "ACCEPT_EULA=Y" \
  -e "MSSQL_SA_PASSWORD=FdeEnterprisePass123!" \
  -p 1433:1433 \
  --name legacy-mssql 
  -d mcr.microsoft.com/mssql/server:2022-latest

  -install all the requiremnets 

  -python scripts/ingest_legacy.py

  # connecting to the data

  use mssql server 


# Phase 1

## SOP Ingestion

using pinecone
get api
save in env 
run ingest_sop_pinecone from scrits

## Security & Semantic Layer

* Created `FDE_VIEWS` schema and `VW_ACTIVE_FLEET` semantic view.
* Created dedicated read-only user `USR_FDE_RO`.
* Granted `SELECT` only on the semantic view.
* Denied direct access/modification of the raw legacy table.
* Verified the view contains **32,065 records**.

### Run Setup

```bash
docker cp scripts/setup_security_and_view.sql legacy-mssql:/tmp/setup_security_and_view.sql

docker exec -it legacy-mssql /opt/mssql-tools18/bin/sqlcmd \
-S localhost -U sa -P '<SQL_ADMIN_PASSWORD>' -C -d master \
-i /tmp/setup_security_and_view.sql
```

The AI agent should connect using `USR_FDE_RO` and query `FDE_VIEWS.VW_ACTIVE_FLEET`, not the raw table.


Go to VS-code > CTRL + N > 'click on plain-text' and use 'sql'

Select the su user and write below :

CREATE TABLE FDE_VIEWS.AgentAuditLog ( LogID INT IDENTITY(1,1) PRIMARY KEY, Timestamp DATETIME DEFAULT GETDATE(), SessionID VARCHAR(50), NodeExecuted VARCHAR(50), ToolName VARCHAR(100), Content NVARCHAR(MAX) -- NVARCHAR to safely handle JSON strings and large LLM outputs );

-- Grant the agent user permission to write only to this specific table

GRANT INSERT ON FDE_VIEWS.AgentAuditLog TO USR_FDE_RO;



