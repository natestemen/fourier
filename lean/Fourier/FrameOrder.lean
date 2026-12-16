import Fourier.Frames

/-!
# Chronological child lists for the batched recursion

A frame records the kind and public width of a call, the same for
either direction. The order here follows the routing and carrier
circuits. Only the accounting proof groups equal-width calls. The
chronological execution keeps all the prescribed interleavings.
-/

namespace Fourier.FrameOrder
open Kind Layout

set_option exponentiation.threshold 8192

/-- Gather the two colors, act on their consecutive intervals, then
undo the gather. The outer switches belong to the parent's local bill. -/
def actionCalls (b : ℕ) : List Frame :=
  [⟨gather,b⟩, ⟨action,(b+1)/2⟩, ⟨action,b/2⟩, ⟨gather,b⟩]

theorem action_order {b : ℕ} (hb : 2 ≤ b) : Children ⟨action,b⟩ (actionCalls b) := by
  have counted := Children.permutation (b := b) (x := (b+1)/2) (y := b/2)
    (by omega) (by omega) (by omega)
  exact counted.perm ((List.Perm.cons _ (List.Perm.swap _ _ _)).trans (List.Perm.swap _ _ _))

theorem action_adjoint {b : ℕ} (hb : 2 ≤ b) : Children ⟨action,b⟩
    [⟨gather,b⟩, ⟨action,b/2⟩, ⟨action,(b+1)/2⟩, ⟨gather,b⟩] :=
  (action_order hb).reverse

/-- Split after an even number of positions. The panel exchanges the
odd positions of the first half with the even positions of the second. -/
def gatherCalls (b : ℕ) : List Frame :=
  let a := 2 * (b/4)
  [⟨gather,a⟩, ⟨gather,b-a⟩, ⟨panel,a/2 + (b-a+1)/2⟩]

theorem gather_order {b : ℕ} (hb : 4 ≤ b) : Children ⟨gather,b⟩ (gatherCalls b) := by
  unfold gatherCalls
  exact Children.evenOdd (by omega) (by omega) (by omega) (by omega)

theorem gather_adjoint {b : ℕ} (hb : 4 ≤ b) : Children ⟨gather,b⟩
    [⟨panel,(b+1)/2⟩, ⟨gather,b-2*(b/4)⟩, ⟨gather,2*(b/4)⟩] := by
  rw [show (b+1)/2 = (2*(b/4))/2 + (b-2*(b/4)+1)/2 by omega]
  exact (gather_order hb).reverse

/-- Generic grid or panel schedule with a save phase, an intervening
list of slab calls, then restoration. The total count of the two
outer phases is charged once, even if their widths or lengths differ. -/
theorem save_restore {k b save slabs restore} (big : 2 ^ 4096 < b)
    (kind : k = grid ∨ k = panel)
    (large : Batch (save ++ restore) (w b) (2 * chunkCalls b))
    (small : Batch slabs (u b) (2 * slabCalls b)) :
    Children ⟨k,b⟩ (save ++ slabs ++ restore) := by
  apply (scheduled_split big kind large small).perm
  rw [List.append_assoc, List.append_assoc]
  exact List.perm_append_comm.append_left _

/-- One forward extraction calls the supported action and then the
smaller Fourier transform. Its adjoint executes these in reverse. -/
def extraction (v : ℕ) : List Frame := [⟨action,v⟩, ⟨grid,v⟩]

/-- One change of a carrier index (including a save or a restoration)
uses an extraction, local work, and the inverse extraction. -/
def changes (v count : ℕ) : List Frame :=
  (List.replicate count (extraction v ++ (extraction v).reverse)).flatten

private theorem changes_batch (v count : ℕ) : Batch (changes v count) v (4*count) := by
  constructor
  · simp [changes, List.length_flatten, extraction, Nat.mul_comm]
  · intro f hf
    obtain ⟨l,hl,he⟩ := List.mem_flatten.mp hf
    rw [(List.mem_replicate.mp hl).2] at he
    simp [extraction] at he
    rcases he with rfl | rfl | rfl <;> exact le_rfl

private theorem join {xs ys : List Frame} {v n m : ℕ}
    (hx : Batch xs v n) (hy : Batch ys v m) : Batch (xs ++ ys) v (n+m) := by
  refine ⟨by rw [List.length_append]; exact Nat.add_le_add hx.1 hy.1, fun f hf => ?_⟩
  exact (List.mem_append.mp hf).elim (hx.2 f) (hy.2 f)

private theorem loops {α : Type} (xs : List α) {g : α → List Frame} {v n : ℕ}
    (hg : ∀ x, Batch (g x) v n) : Batch (xs.flatMap g) v (xs.length * n) := by
  induction xs with
  | nil => simp [Batch]
  | cons a xs ih =>
    rw [List.flatMap_cons, List.length_cons, Nat.succ_mul, Nat.add_comm]
    exact join (hg a) ih

/-- An equal-sign encounter saves the two lists of secondary chunks,
changes at most one index per band at each grouped stage, and restores
the chunks. The padded schedule includes slots for idle bands. -/
def secondary (v s j : ℕ) : List Frame :=
  changes v (2*j) ++
    (List.range (s^2 + 4*s + 1)).flatMap (fun _ => changes v (2*j*s)) ++
    changes v (2*j)

private theorem secondary_batch (v s j : ℕ) : Batch (secondary v s j) v
    (2 * (8*j + (s^2 + 4*s + 1) * (4*j*s))) := by
  have group := loops (List.range (s^2 + 4*s + 1)) (fun _ => changes_batch v (2*j*s))
  rw [List.length_range] at group
  rw [show 2 * (8*j + (s^2 + 4*s + 1) * (4*j*s)) =
      4*(2*j) + (s^2 + 4*s + 1) * (4*(2*j*s)) + 4*(2*j) by ring]
  exact join (join (changes_batch _ _) group) (changes_batch _ _)

/-- Change both participating bands to the required orientations,
execute the optional secondary panel, then undo those changes. -/
def encounter (v s j : ℕ) (sameSign : Bool) : List Frame :=
  changes v (2*(2*j+1)) ++ (if sameSign then secondary v s j else []) ++
    changes v (2*(2*j+1))

theorem encounter_batch (v s j : ℕ) (sameSign : Bool) :
    Batch (encounter v s j sameSign) v (2 * perEncounter s j) := by
  have branch : Batch (if sameSign then secondary v s j else []) v
      (2 * (8*j + (s^2 + 4*s + 1) * (4*j*s))) := by
    split
    · exact secondary_batch v s j
    · simp [Batch]
  rw [show 2 * perEncounter s j = 4*(2*(2*j+1)) +
      2 * (8*j + (s^2 + 4*s + 1) * (4*j*s)) + 4*(2*(2*j+1)) by unfold perEncounter; ring]
  exact join (join (changes_batch _ _) branch) (changes_batch _ _)

/-- A sign flag for each primary encounter, in the order of the sweep.
Wide extractions occur both before and after the narrow calls. -/
def transferCalls (b : ℕ) (flags : List Bool) : List Frame :=
  changes (w b) (2 * chunks b) ++
    flags.flatMap (encounter (u b) (t b) (J (t b))) ++
    changes (w b) (2 * chunks b)

theorem transfer_order {k : Kind} {b : ℕ} (big : 2 ^ 4096 < b)
    (kind : k = grid ∨ k = panel) {flags : List Bool}
    (count : flags.length ≤ (chunks b * t b)^2) :
    Children ⟨k,b⟩ (transferCalls b flags) := by
  apply save_restore big kind
  · have h := changes_batch (w b) (2 * chunks b)
    rw [two_mul (chunkCalls b), chunkCalls]
    exact join h h
  · have h := loops flags (encounter_batch (u b) (t b) (J (t b)))
    refine ⟨h.1.trans ?_, h.2⟩
    unfold slabCalls
    rw [← Nat.mul_assoc, Nat.mul_comm flags.length, Nat.mul_assoc]
    exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ count)

/-- The full grid always uses opposite signs and visits every pair. -/
def gridCalls (b : ℕ) := transferCalls b (List.replicate ((chunks b * t b)^2) false)

theorem grid_order {b : ℕ} (big : 2 ^ 4096 < b) :
    Children ⟨grid,b⟩ (gridCalls b) :=
  transfer_order big (Or.inl rfl) (by simp)

theorem grid_adjoint {b : ℕ} (big : 2 ^ 4096 < b) :
    Children ⟨grid,b⟩ (gridCalls b).reverse :=
  (grid_order big).reverse

/-- A panel may choose either orientation test result independently at
each encounter. Its actual public flags are a specialization. -/
def panelCalls (b : ℕ) (same : Fin ((chunks b * t b)^2) → Bool) :=
  transferCalls b (List.ofFn same)

theorem panel_order {b : ℕ} (big : 2 ^ 4096 < b)
    (same : Fin ((chunks b * t b)^2) → Bool) :
    Children ⟨panel,b⟩ (panelCalls b same) :=
  transfer_order big (Or.inr rfl) (by simp)

theorem panel_adjoint {b : ℕ} (big : 2 ^ 4096 < b)
    (same : Fin ((chunks b * t b)^2) → Bool) :
    Children ⟨panel,b⟩ (panelCalls b same).reverse :=
  (panel_order big same).reverse

end Fourier.FrameOrder
