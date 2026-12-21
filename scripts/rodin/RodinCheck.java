// SPDX-FileCopyrightText: 2026 Active Inference Institute
// SPDX-License-Identifier: Apache-2.0

package connector;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.eclipse.core.resources.*;
import org.eclipse.core.runtime.IPath;
import org.eclipse.core.runtime.NullProgressMonitor;
import org.eclipse.core.runtime.Platform;
import org.eclipse.equinox.app.IApplication;
import org.eclipse.equinox.app.IApplicationContext;
import org.eventb.core.*;
import org.eventb.core.seqprover.*;
import org.eventb.core.seqprover.tactics.BasicTactics;
import org.rodinp.core.RodinCore;

/** Build one freshly exported project in a disposable Rodin workspace. */
public final class RodinCheck implements IApplication {
    private final NullProgressMonitor progress = new NullProgressMonitor();
    private final IProofMonitor monitor = new IProofMonitor() {
        public boolean isCanceled() { return progress.isCanceled(); }
        public void setCanceled(boolean value) { progress.setCanceled(value); }
        public void setTask(String task) { progress.setTaskName(task); }
    };
    private final List<String> rows = new ArrayList<>();

    @Override
    public Object start(IApplicationContext context) throws Exception {
        var workspace = ResourcesPlugin.getWorkspace();
        var settings = workspace.getDescription();
        settings.setAutoBuilding(false);
        workspace.setDescription(settings);
        var root = IPath.fromOSString(System.getProperty("input"));
        var description = workspace.loadProjectDescription(root.append(".project"));
        description.setLocation(root);
        var project = workspace.getRoot().getProject(description.getName());
        project.create(description, progress);
        project.open(progress);
        project.setDefaultCharset("UTF-8", progress);
        project.refreshLocal(IResource.DEPTH_INFINITE, progress);
        workspace.build(IncrementalProjectBuilder.FULL_BUILD, progress);

        var rodin = RodinCore.valueOf(project);
        if (!project.hasNature(RodinCore.NATURE_ID) || !rodin.hasBuildState()) {
            throw new IllegalStateException("Rodin did not build the project");
        }
        rows.add(String.join("\t", "runtime", Platform.getBundle("org.rodinp.platform")
            .getVersion().toString(), Platform.getBundle("org.eventb.core").getVersion().toString(),
            System.getProperty("java.version")));
        boolean valid = true;
        for (var mark : project.findMarkers(IMarker.PROBLEM, true, IResource.DEPTH_INFINITE)) {
            if (mark.getAttribute(IMarker.SEVERITY, -1) >= IMarker.SEVERITY_WARNING) {
                rows.add("problem\t" + mark.getAttribute("code", "build-marker"));
                valid = false;
            }
        }
        List<IEventBRoot> sources = new ArrayList<>();
        sources.addAll(List.of(rodin.getRootElementsOfType(IContextRoot.ELEMENT_TYPE)));
        sources.addAll(List.of(rodin.getRootElementsOfType(IMachineRoot.ELEMENT_TYPE)));
        for (var source : sources) {
            var sc = source instanceof IMachineRoot
                ? source.getSCMachineRoot() : source.getSCContextRoot();
            if (!sc.exists() || !sc.isAccurate()) {
                rows.add("problem\tinaccurate-" + source.getComponentName());
                valid = false;
            }
        }
        for (var source : sources) {
            var obligations = source.getPORoot().getSequents();
            var statuses = source.getPSRoot().getStatuses();
            rows.add("component\t" + source.getComponentName() + "\t" + obligations.length
                + "\t" + statuses.length);
            for (var po : obligations) {
                check(source, po, valid && statuses.length == obligations.length);
            }
        }
        workspace.save(true, progress);
        rows.add("end");
        Files.write(Path.of("rodin.tsv"), rows);
        return IApplication.EXIT_OK;
    }

    private boolean current(IPOSequent po, IPSStatus status) throws Exception {
        return po.isAccurate() && po.hasPOStamp() && status.exists() && !status.isBroken()
            && status.hasPOStamp() && po.getPOStamp() == status.getPOStamp()
            && po.equals(status.getPOSequent());
    }

    private void check(IEventBRoot source, IPOSequent po, boolean valid) throws Exception {
        String name = po.getElementName();
        var status = source.getPSRoot().getStatus(name);
        int initial = status.exists() ? status.getConfidence() : -1;
        int saved = -1, replayed = -1;
        String result = "failed";
        if (valid && current(po, status)) {
            var component = EventBPlugin.getProofManager().getProofComponent(source);
            var attempt = component.createProofAttempt(name, "connector", progress);
            try {
                var tree = attempt.getProofTree();
                if (!ProverLib.isDischarged(initial) && !Boolean.getBoolean("autoOnly")) {
                    var auto = EventBPlugin.getAutoPostTacticManager().getSelectedAutoTactics(source);
                    new SupportTactics(tree, monitor, auto).apply();
                    if (tree.isClosed() && ProverLib.isDischarged(tree.getConfidence())) {
                        attempt.commit(false, progress);
                        component.save(progress, false);
                    }
                }
                saved = status.getConfidence();
                var proof = status.getProof();
                if (current(po, status) && proof.exists() && proof.getConfidence() == saved) {
                    if (!ProverLib.isDischarged(saved)) {
                        result = "open";
                    } else {
                        // Re-run the stored proof's reasoners on a new tree for this sequent.
                        var fresh = ProverFactory.makeProofTree(tree.getSequent(), po);
                        var skeleton = proof.getSkeleton(attempt.getFormulaFactory(), progress);
                        var failure = BasicTactics.rebuildTac(skeleton).apply(fresh.getRoot(), monitor);
                        replayed = fresh.getConfidence();
                        if (failure == null && !monitor.isCanceled() && !attempt.isBroken()
                                && fresh.isClosed() && saved == replayed && ProverLib.isDischarged(replayed)) {
                            result = "discharged";
                        }
                    }
                }
            } finally {
                attempt.dispose();
            }
        }
        rows.add("po\t" + source.getComponentName() + "\t" + name + "\t" + result + "\t"
            + initial + "\t" + saved + "\t" + replayed);
    }

    @Override
    public void stop() { monitor.setCanceled(true); }
}
