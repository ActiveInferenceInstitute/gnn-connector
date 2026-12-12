import java.nio.file.Files;
import java.nio.file.Path;
import org.neo4j.configuration.GraphDatabaseSettings;
import org.neo4j.graphdb.QueryExecutionException;
import org.neo4j.dbms.api.DatabaseManagementServiceBuilder;

/** Run the exported fixture against a fresh, embedded Community database on disk. */
class CypherGraph {
    public static void main(String[] args) throws Exception {
        var management = new DatabaseManagementServiceBuilder(Path.of(args[1]))
            .setConfig(GraphDatabaseSettings.pagecache_memory, 16L * 1024 * 1024)
            .build();
        try {
            var database = management.database(GraphDatabaseSettings.DEFAULT_DATABASE_NAME);
            var statements = Files.readAllLines(Path.of(args[0]));
            for (int run = 0; run < Integer.parseInt(args[2]); run++) {
                try (var tx = database.beginTx()) {
                    for (String line : statements) {
                        String statement = line.strip();
                        if (statement.isEmpty() || statement.startsWith("//")) continue;
                        if (!statement.endsWith(";")) throw new IllegalArgumentException("unfinished statement");
                        try (var result = tx.execute(statement.substring(0, statement.length() - 1))) {
                            while (result.hasNext()) result.next();
                        }
                    }
                    tx.commit();
                }
            }
            try (var tx = database.beginTx()) {
                // Return actual vertices, identities and directed typed relationships.
                String[] queries = {
                    "MATCH (g:CIRGraph) RETURN g.graph_id AS value ORDER BY value",
                    "MATCH (n:CIRNode) RETURN n.cir_id + '|' + n.cir_kind AS value ORDER BY value",
                    "MATCH (a:CIRNode)-[r]->(b:CIRNode) RETURN a.cir_id + '|' + type(r) + '|' + b.cir_id AS value ORDER BY value"
                };
                String[] labels = {"GRAPH", "NODE", "EDGE"};
                for (int i = 0; i < queries.length; i++) {
                    try (var rows = tx.execute(queries[i])) {
                        while (rows.hasNext()) System.out.println(labels[i] + "\t" + rows.next().get("value"));
                    }
                }
            }
            try (var tx = database.beginTx()) {
                try (var ignored = tx.execute("MATCH (n:CIRNode) RETURN undefinedVariable")) {
                    throw new IllegalStateException("invalid variable was accepted");
                } catch (QueryExecutionException expected) {
                    System.out.println("NEGATIVE\trejected");
                }
            }
        } finally {
            management.shutdown();
        }
    }
}
