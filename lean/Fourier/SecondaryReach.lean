import Fourier.SecondaryInput

/-!
# State immediately before a band crossing

The prefix executes all earlier stages, the direct carrier changes
for the current stage, and any initial part of that stage's mixed
ribbon program. It is the transported state with just the current
profile loaded. This identity holds at every prefix, not just when
the last restoration cancels the changes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary
open Young Young.Cut.Panel Contents.Reading.Bank Carrier.Circuit

variable {N v j a : ℕ} {P : Plan N} {X : Type} (D : Action N X) (A : Shapes P v j)

def reach (a : ℕ) (xs : List Slot) (prev : List Stage) (q : Slot → Bool)
    (cs : List Crossing) (z : X → ℂ) :=
  let d := final (fun _ => false) prev
  let current := advance xs (moves prev)
  let prior := process D A xs a xs (fun _ => false) prev z
  let entered := Seeds.layer (carriers D a (volume A) current) d q xs prior
  D (execute A a cs).perm entered

variable {xs ys zs : List Slot} {prev : List Stage} {cs : List Crossing}

theorem Trace.target {ms : List Move} (t : Trace xs ms ys) : advance xs ms = ys := by
  have h : Trace xs (ms ++ []) ys := by rwa [List.append_nil]
  have same {u v : List Slot} (r : Trace u [] v) : u = v := by cases r; rfl
  exact same h.split.2

theorem reach_eq (law : Law D) (nd : xs.Nodup) (fit : a + width (volume A) xs ≤ N)
    (done : Sweep xs prev ys) (part : Trace ys (cs.map Crossing.move) zs)
    (mixed : ∀ c ∈ cs, c.Mixed) (q : Slot → Bool) (z : X → ℂ) :
    reach D A a xs prev q cs z =
      D (run N (volume A) a (moves prev ++ cs.map Crossing.move)).perm
        (Seeds.load (carriers D a (volume A) xs) q xs z) := by
  have nd' := done.trace.perm.nodup_iff.mp nd
  have fit' : a + width (volume A) ys ≤ N := by rwa [← width_perm _ done.trace.perm]
  have pr := process_exact D A xs law nd done nd fit (fun _ => false) z
  rw [Seeds.load_false] at pr
  have natural := Seeds.layer_across (carriers_law law a (volume A) xs) xs
    (fun x _ => done.trace.across nd' fit law x) (fun _ => false) q z
  change Seeds.load _ _ _ (D _ z) = D _ (Seeds.load _ _ _ z) at natural
  rw [reach,pr,done.trace.target,Seeds.layer_changes (carriers_law law _ _ _) (independent law fit')
    _ nd,natural,(execute_cert A part mixed fit').1,law.mul,run_append]

theorem reach_prepared (law : Law D) (nd : xs.Nodup) (fit : a + width (volume A) xs ≤ N)
    (done : Sweep xs prev ys) (part : Trace ys (cs.map Crossing.move) zs)
    (mixed : ∀ c ∈ cs, c.Mixed) (q : Slot → Bool) {z : X → ℂ} {x : Slot}
    (mem : x ∈ zs) {μ : Contents.Shape (volume A x)}
    (prep : Seeds.Seeded (carriers D a (volume A) xs x) μ false z) :
    Seeds.Seeded (carriers D a (volume A) zs x) μ (q x)
      (reach D A a xs prev q cs z) := by
  have t := done.trace.append part
  rw [reach_eq D A law nd fit done part mixed]
  exact t.prepared law nd fit nd (t.perm.mem_iff.mpr mem) q prep

end Fourier.Secondary
