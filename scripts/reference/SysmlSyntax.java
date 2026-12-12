import org.eclipse.emf.common.util.URI;
import java.nio.file.Path;
import java.util.TreeSet;
import org.eclipse.emf.ecore.EObject;
import org.eclipse.emf.ecore.EPackage;
import org.omg.sysml.lang.sysml.SysMLPackage;
import org.omg.sysml.logic.SysMLLogicStandaloneSetup;
import org.eclipse.xtext.resource.XtextResource;
import org.eclipse.xtext.resource.XtextResourceSet;
import org.omg.sysml.xtext.SysMLStandaloneSetup;

/** Parse local text with the OMG Pilot's Xtext grammar, without resolving external resources. */
class SysmlSyntax {
    public static void main(String[] args) throws Exception {
        SysMLLogicStandaloneSetup.doSetup();
        EPackage.Registry.INSTANCE.put(SysMLPackage.eNS_URI, SysMLPackage.eINSTANCE);
        var injector = new SysMLStandaloneSetup().createInjectorAndDoEMFRegistration();
        var resources = injector.getInstance(XtextResourceSet.class);
        var uri = URI.createFileURI(Path.of(args[0]).toAbsolutePath().toString());
        XtextResource resource = (XtextResource)resources.getResource(uri, true);
        var result = resource.getParseResult();
        if (result.hasSyntaxErrors()) {
            for (var problem : result.getSyntaxErrors()) {
                System.err.println("syntax error at line " + problem.getStartLine()
                    + ": " + problem.getSyntaxErrorMessage().getMessage());
            }
            System.exit(2);
        }
        var states = new TreeSet<String>();
        int transitions = 0;
        for (var children = result.getRootASTElement().eAllContents(); children.hasNext();) {
            EObject item = children.next();
            String type = item.eClass().getName();
            if (type.equals("StateUsage")) {
                Object name = item.eGet(item.eClass().getEStructuralFeature("declaredName"));
                if (name instanceof String text) {
                    states.add(text);
                }
            } else if (type.equals("TransitionUsage")) {
                transitions++;
            }
        }
        System.out.println("STATES\t" + String.join(",", states));
        System.out.println("TRANSITIONS\t" + transitions);
    }
}
