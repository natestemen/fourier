import Fourier.PrimaryCircuit

/-!
# The actual public child list of a primary panel

Save and restore lists are on opposite sides of the encounter
sweep. The two slab changes surround the secondary timeline exactly
when the public orientation test returned equal signs.
-/

noncomputable section
namespace Fourier.Primary
open Secondary Contents.Reading Contents.Reading.Bank FrameOrder Layout

variable {b : ℕ}

def callsAt {α : Type} (v : ℕ) (xs : List α) :=
  xs.flatMap fun _ => extraction v ++ (extraction v).reverse

theorem callsAt_eq {α : Type} (v : ℕ) (xs : List α) :
    callsAt v xs = changes v xs.length := by
  simp only [callsAt,List.flatMap_def,List.map_const',changes]

def slabList (z : ℕ) (m : Task b) :=
  bandTags (m.meeting z).left.band ++ bandTags (m.meeting z).right.band

def localCalls (z : ℕ) (m : Task b) :=
  callsAt (u b) (slabList z m) ++
    (if m.same z then (timeline (t b) (J (t b))).flatMap (Operation.calls (u b)) else []) ++
  callsAt (u b) (slabList z m).reverse

theorem local_eq (z : ℕ) (m : Task b) :
    localCalls z m = FrameOrder.encounter (u b) (t b) (J (t b)) (m.same z) := by
  have len : (slabList z m).length = 2*(2*J (t b)+1) := by
    simp only [slabList,bandTags,List.length_append,List.length_ofFn,count,two_mul]
  rw [localCalls,timeline_exact,callsAt_eq,callsAt_eq,List.length_reverse,len]
  rfl

def calls (b z : ℕ) :=
  callsAt (w b) (Chunks.keys (chunks b)).reverse ++
    (tasks b).flatMap (localCalls z) ++ callsAt (w b) (Chunks.keys (chunks b))

def flags (b z : ℕ) := (tasks b).map (fun m => m.same z)

theorem flags_length (b z : ℕ) : (flags b z).length = (chunks b * t b)^2 := by
  rw [flags,List.length_map,task_length]

def sameAt (b z : ℕ) (i : Fin ((chunks b * t b)^2)) := (flags b z)[i.val]'(by
  rw [flags_length];exact i.isLt)

theorem sameAt_eq (b z : ℕ) : List.ofFn (sameAt b z) = flags b z := by
  apply List.ext_getElem
  · rw [List.length_ofFn,flags_length]
  · intro i h h'
    rw [List.getElem_ofFn]
    rfl

theorem calls_exact (b z : ℕ) : calls b z = panelCalls b (sameAt b z) := by
  rw [calls,callsAt_eq,callsAt_eq,List.length_reverse,Chunks.keys_length,
    panelCalls,sameAt_eq,transferCalls,flags,List.flatMap_map]
  rw [show localCalls (b := b) z = (fun m => FrameOrder.encounter (u b) (t b) (J (t b))
      (m.same z)) from funext (local_eq z)]

set_option exponentiation.threshold 8192 in
theorem public_order (big : 2^4096 < b) (z : ℕ) :
    Children ⟨Kind.panel,b⟩ (calls b z) ∧ Children ⟨Kind.panel,b⟩ (calls b z).reverse := by
  rw [calls_exact]
  exact ⟨panel_order big _,panel_adjoint big _⟩

end Fourier.Primary
