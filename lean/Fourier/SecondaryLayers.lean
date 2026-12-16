import Fourier.SecondaryNatural
import Fourier.SecondaryRibbonProgram

/-!
# Executing the successive carrier changes

Each stage changes each band's orientation at most once at its
*current* interval, and then runs all its mixed ribbon exchanges.
No orientation-dependent scalar or hidden reset remains at the
end. The theorem is an identity on arbitrary amplitudes of the
ambient action, so it also holds with entangled saved registers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary
open Young Young.Cut.Panel Contents.Reading.Bank Carrier.Circuit Benes

def advance : List Slot → List Move → List Slot
  | xs,[] => xs
  | xs,m :: ms => advance (m.pre ++ m.y :: m.x :: xs.drop (m.pre.length+2)) ms

variable {ms ns : List Move} {xs ys : List Slot}

theorem Trace.split (h : Trace xs (ms ++ ns) ys) :
    Trace xs ms (advance xs ms) ∧ Trace (advance xs ms) ns ys := by
  induction ms generalizing xs with
  | nil => exact ⟨.nil _,h⟩
  | cons m ms ih =>
    obtain ⟨p,x,y⟩ := m
    rw [List.cons_append] at h
    cases h with
    | @cons _ _ _ r _ _ rest =>
      have eq : (p ++ x :: y :: r).drop (p.length + 2) = r := by
        rw [← List.drop_drop,List.drop_left]
        rfl
      rw [advance]
      dsimp only
      rw [eq]
      exact ⟨.cons (ih rest).1,(ih rest).2⟩

theorem run_append (N : ℕ) (w : Slot → ℕ) (a : ℕ) (ms ns : List Move) :
    (run N w a (ms ++ ns)).perm = (run N w a ns).perm * (run N w a ms).perm := by
  induction ms with
  | nil => simp only [List.nil_append,run,Program.perm,mul_one]
  | cons m ms ih => rw [List.cons_append,run,Program.perm,ih,run,Program.perm,mul_assoc]

def final : (Slot → Bool) → List Stage → Slot → Bool
  | d,[] => d
  | _,s :: ss => final s.vertical ss

theorem final_reset (d : Slot → Bool) (ss : List Stage) :
    final d (ss ++ [reset]) = fun _ => false := by
  induction ss generalizing d with
  | nil => rfl
  | cons s ss ih => exact ih _

variable {N v j a : ℕ} {P : Plan N} {X : Type} (D : Action N X) (A : Shapes P v j)
    (ids : List Slot)

def process (a : ℕ) : List Slot → (Slot → Bool) → List Stage → (X → ℂ) → X → ℂ
  | _,_,[],z => z
  | xs,d,s :: ss,z =>
    let next := Seeds.layer (carriers D a (volume A) xs) d s.vertical ids z
    let p := execute A a (crossings [s])
    process a (advance xs s.moves) s.vertical ss (D p.perm next)

theorem process_exact {ss : List Stage} (law : Law D) (uniq : ids.Nodup)
    (sweep : Sweep xs ss ys) (nd : xs.Nodup)
    (fit : a + width (volume A) xs ≤ N) (d : Slot → Bool) (z : X → ℂ) :
    process D A ids a xs d ss (Seeds.load (carriers D a (volume A) xs) d ids z) =
      Seeds.load (carriers D a (volume A) ys) (final d ss) ids
        (D (run N (volume A) a (moves ss)).perm z) := by
  induction ss generalizing xs d z with
  | nil =>
    have t : Trace xs [] ys := sweep.trace
    cases t
    change _ = Seeds.load _ _ _ (D 1 z)
    rw [law.one]
    rfl
  | cons s ss ih =>
    have t : Trace xs (s.moves ++ moves ss) ys := sweep.trace
    obtain ⟨step,rest⟩ := t.split
    have nd' := step.perm.nodup_iff.mp nd
    have fit' : a + width (volume A) (advance xs s.moves) ≤ N :=
      by rwa [← width_perm _ step.perm]
    have tail : Sweep (advance xs s.moves) ss ys :=
      ⟨rest,fun u hu => sweep.mixed u (List.mem_cons_of_mem _ hu)⟩
    have cert : (execute A a (crossings [s])).perm = (run N (volume A) a s.moves).perm := by
      have tr : Trace xs ((crossings [s]).map Crossing.move) (advance xs s.moves) := by
        rw [forget,moves_single]; exact step
      have mix : ∀ c ∈ crossings [s], c.Mixed := by
        intro c hc
        simp only [crossings,List.flatMap_cons,List.flatMap_nil,List.append_nil] at hc
        obtain ⟨m,hm,rfl⟩ := List.mem_map.mp hc
        exact sweep.mixed s List.mem_cons_self m hm
      have e := (execute_cert A tr mix fit).1
      rwa [forget,moves_single] at e
    have natural := Seeds.layer_across (carriers_law law a (volume A) xs) ids
      (fun x _ => step.across nd' fit law x) (fun _ => false) s.vertical z
    change Seeds.load _ _ _ (D _ z) = D _ (Seeds.load _ _ _ z) at natural
    rw [process,Seeds.layer_changes (carriers_law law _ _ _) (independent law fit) _ uniq,
      cert,← natural,ih tail nd' fit',final,law.mul,
      show moves (s :: ss) = s.moves ++ moves ss by rfl,run_append]

def panel (s : ℕ) (z : X → ℂ) :=
  process D A (initial false s j) P.a (initial false s j) (fun _ => false) (schedule s j) z

theorem panel_exact {s : ℕ} (law : Law D) (cov : Covers P s j (volume A)) (z : X → ℂ) :
    panel D A s z = D P.perm z := by
  have fit : P.a + width (volume A) (initial false s j) ≤ N := by
    change P.a + width (volume A) (slots false s j ++ slots true s j) ≤ N
    rw [width_append,cov.first,cov.second]
    exact width_fit P
  have e := process_exact D A _ law (unique false s j) (sweep s j) (unique false s j) fit
    (fun _ => false) z
  have last : final (fun _ => false) (schedule s j) = fun _ => false := final_reset _ _
  rw [Seeds.load_false,last,Seeds.load_false] at e
  exact e.trans (congrArg (fun p => D p z) cov.exact)

end Fourier.Secondary
