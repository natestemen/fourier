import Fourier.ReadingPrepared

/-!
# One encounter between two stored chunks

Only the two participating bands change orientation. At the entrance
both sets of run characters hold on the same vector. Applying any linear
kernel with the prescribed signed restriction suffices. The reverse
slab calls are made at the destination, with the original saved bank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading.Bank
open Young Strip Layout Carrier.Circuit

variable {I X Y : Type} {k : I → ℕ} {b : ℕ}

/-- A request selects a whole band, with one public orientation. -/
structure Request (I : Type) (b : ℕ) where
  id : I
  band : Fin (t b)
  sign : Orientation

namespace Request

variable (a : Request I b) (D : Family k X) (m : MemoryFile k)

def enter := start (D a.id) (fun _ => a.sign) (bandTags a.band) (m a.id)
def leave := finish (D a.id) (fun _ => a.sign) (bandTags a.band) (m a.id)

def Ready (v : X → ℂ) : Prop :=
  match m a.id with
  | none => v = 0
  | some r => Signed (D a.id) r.1 a.sign a.band v

variable {D} {E : Family k Y} {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

theorem enter_across (law : Law (D a.id)) (c : Across (D a.id) (E a.id) L) (v : X → ℂ) :
    a.enter E m (L v) = L (a.enter D m v) := by
  unfold enter
  cases m a.id with
  | none => rfl
  | some r => rw [start,start]; exact send_across r.1 law c _ _ _ _

theorem cancel (law : Law (D a.id)) (c : Across (D a.id) (E a.id) L) (v : X → ℂ) :
    a.leave E m (L (a.enter D m v)) = L v := by
  unfold enter leave
  cases m a.id with
  | none => rfl
  | some r => rw [start,finish]; exact back_across r.1 law c _ _ _ _

theorem ready (sch : Schedule b) (fit : k a.id ≤ w b)
    {v : X → ℂ} (prep : Prepared b (D a.id) (m a.id) v) :
    a.Ready D m (a.enter D m v) := by
  unfold Ready enter
  cases hm : m a.id with
  | none =>
    rw [hm] at prep
    exact prep
  | some r =>
    rw [hm] at prep
    exact prepared_signed sch fit r prep a.sign a.band

theorem ready_map (c : Across (D a.id) (E a.id) L)
    {v : X → ℂ} (h : a.Ready D m v) : a.Ready E m (L v) := by
  unfold Ready at *
  cases hm : m a.id with
  | none =>
    rw [hm] at h
    change v = 0 at h
    rw [h]; exact map_zero _
  | some r =>
    rw [hm] at h
    intro s i g
    change E a.id _ (L v) = _
    rw [c]
    exact (congrArg L (h s i g)).trans (map_smul L _ _)

theorem across_other (law : ∀ i, Law (D i)) (ind : Independent D)
    {i : I} (ne : i ≠ a.id) :
    Across (D i) (D i) (a.enter D m) := by
  intro g v
  exact (a.enter_across m (law _) (L := (D i g).toLinearMap) (ind i a.id ne g) v).symm

end Request

structure Meeting (I : Type) (b : ℕ) where
  left : Request I b
  right : Request I b
  distinct : left.id ≠ right.id

namespace Meeting
variable (q : Meeting I b) (D : Family k X) (E : Family k Y) (m : MemoryFile k)

def enter := (q.right.enter D m).comp (q.left.enter D m)

def leave := (q.left.leave E m).comp (q.right.leave E m)

def SignedInput (v : X → ℂ) := q.left.Ready D m v ∧ q.right.Ready D m v

variable {D E} {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

theorem cancel (law : ∀ i, Law (D i)) (c : ∀ i, Across (D i) (E i) L) (v : X → ℂ) :
    q.leave E m (L (q.enter D m v)) = L v := by
  rw [enter,leave,LinearMap.comp_apply,LinearMap.comp_apply,
    q.right.cancel m (law _) (c _),q.left.cancel m (law _) (c _)]

theorem ready (law : ∀ i, Law (D i)) (ind : Independent D)
    (sch : Schedule b) (fit : ∀ i, k i ≤ w b)
    {v : X → ℂ} (prep : ∀ i, Prepared b (D i) (m i) v) :
    q.SignedInput D m (q.enter D m v) :=
  ⟨q.left.ready_map m (q.right.across_other m law ind q.distinct)
      (q.left.ready m sch (fit _) (prep _)),
    q.right.ready m sch (fit _)
      ((prep _).map (q.left.across_other m law ind q.distinct.symm))⟩

/-- Only the signed restriction of the kernel is used. -/
theorem crossing (law : ∀ i, Law (D i)) (ind : Independent D)
    (sch : Schedule b) (fit : ∀ i, k i ≤ w b)
    (c : ∀ i, Across (D i) (E i) L)
    (P : (X → ℂ) →ₗ[ℂ] Y → ℂ)
    (kernel : ∀ u, q.SignedInput D m u → P u = L u)
    {v : X → ℂ} (prep : ∀ i, Prepared b (D i) (m i) v) :
    q.leave E m (P (q.enter D m v)) = L v := by
  rw [kernel _ (q.ready m law ind sch fit prep),q.cancel m law c]

end Meeting

end Fourier.Contents.Reading.Bank
