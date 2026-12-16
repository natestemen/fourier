import Fourier.PieriWindow
import Fourier.RectangleSchedule

/-!
# Switching between an ordered and compressed run pair

Each sector has its own boundary, active width and orientation. The raw
map is a sequence of controlled one-particle operations. The compressed
map is a single exterior power with the appropriate endpoint signs.
The factorization is valid on every input column in either direction.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule
open SignedWindow SignedWindow.Data Boundary

/-- For the vertical orientation, the boundary uses transposed coordinates
and the decoration provides the two physical endpoint counts. -/
structure Tile where
  n : ℕ
  h : ℕ
  b : Nodes n
  vertical : Option b.table.normalized.Physical

namespace Tile
variable (t : Tile)

abbrev Source := t.b.table.normalized.In t.h
abbrev Target := t.b.table.normalized.Out t.h
abbrev Words := Fin t.h → t.b.Label

def prepare : Matrix t.Words t.Source ℂ :=
  let K := t.b.table.normalized.wordInput t.h
  match t.vertical with
  | none => Data.input K
  | some v => v.symmetricIn K

def expand : Matrix t.Words t.Target ℂ :=
  let L := t.b.table.normalized.wordAlphabet t.h
  match t.vertical with
  | none => signed L
  | some v => v.symmetricOut L

def ordered : Matrix t.Words t.Words ℂ :=
  match t.vertical with
  | none => t.b.table.stream t.h
  | some v => Physical.verticalSweep v t.h

def compressed : Matrix t.Target t.Source ℂ :=
  match t.vertical with
  | none => t.b.table.normalized.block t.h
  | some v => v.verticalBlock t.h

theorem agreement : t.ordered * t.prepare = t.expand * t.compressed := by
  unfold ordered prepare expand compressed
  cases t.vertical with
  | none => exact horizontal_stream t.b.interlaced t.h
  | some v => exact Physical.vertical_output t.b.interlaced v t.h

theorem ordered_columns : t.orderedᴴ * t.ordered = 1 := by
  unfold ordered
  cases t.vertical with
  | none => exact stream_columns t.b.interlaced t.h
  | some v => exact Physical.vertical_columns t.b.interlaced v t.h

theorem compressed_columns : t.compressedᴴ * t.compressed = 1 := by
  unfold compressed
  cases t.vertical with
  | none => exact (t.b.interlaced.unitary t.h).1
  | some v =>
    exact v.verticalBlock_columns t.h t.b.interlaced.normalizedBoundary.boundary
      t.b.interlaced.one_particle.1

theorem compressed_rows : t.compressed * t.compressedᴴ = 1 := by
  unfold compressed
  cases t.vertical with
  | none => exact (t.b.interlaced.unitary t.h).2
  | some v =>
    exact v.verticalBlock_rows t.h t.b.interlaced.normalizedBoundary.boundary
      t.b.interlaced.one_particle.2

theorem inverse_agreement : t.orderedᴴ * t.expand = t.prepare * t.compressedᴴ := by
  have he := congrArg (fun A => t.orderedᴴ * A * t.compressedᴴ) t.agreement
  simp only [← Matrix.mul_assoc, t.ordered_columns, Matrix.one_mul] at he
  simpa only [Matrix.mul_assoc, t.compressed_rows, Matrix.mul_one] using he.symm

end Tile

/-- The spectator includes the untouched matching and exterior paths.
Only the current signed sector is changed. -/
structure Split (I O : Type) where
  Sector : Type
  tile : Sector → Tile
  incoming : (Σ s, (tile s).Source) ≃ I
  outgoing : (Σ s, (tile s).Target) ≃ O

namespace Split
variable {I O : Type} (z : Split I O)

private def blocks {S : Type} {A B : S → Type} [∀ s, Fintype (A s)]
    (l : (Σ s, A s) ≃ I) (r : (Σ s, B s) ≃ O) (D : ∀ s, Matrix (B s) (A s) ℂ) :
    (I → ℂ) →ₗ[ℂ] (O → ℂ) where
  toFun x y :=
    let a := r.symm y
    (D a.1 *ᵥ fun i => x (l ⟨a.1,i⟩)) a.2
  map_add' x y := by
    funext o
    simp [Matrix.mulVec, dotProduct, mul_add, Finset.sum_add_distrib]
  map_smul' c x := by
    funext o
    simp [Matrix.mulVec, dotProduct, Finset.mul_sum, mul_left_comm]

def layer := blocks z.incoming z.outgoing fun s => (z.tile s).compressed
def back := blocks z.outgoing z.incoming fun s => (z.tile s).compressedᴴ

theorem layer_at (x : I → ℂ) (s : z.Sector) (a : (z.tile s).Target) :
    z.layer x (z.outgoing ⟨s,a⟩) =
      ((z.tile s).compressed *ᵥ fun i => x (z.incoming ⟨s,i⟩)) a := by
  exact congrArg (fun j : Σ s, (z.tile s).Target =>
    ((z.tile j.1).compressed *ᵥ fun i => x (z.incoming ⟨j.1,i⟩)) j.2)
    (z.outgoing.symm_apply_apply ⟨s,a⟩)

theorem back_at (x : O → ℂ) (s : z.Sector) (a : (z.tile s).Source) :
    z.back x (z.incoming ⟨s,a⟩) =
      ((z.tile s).compressedᴴ *ᵥ fun i => x (z.outgoing ⟨s,i⟩)) a := by
  exact congrArg (fun j : Σ s, (z.tile s).Source =>
    ((z.tile j.1).compressedᴴ *ᵥ fun i => x (z.outgoing ⟨j.1,i⟩)) j.2)
    (z.incoming.symm_apply_apply ⟨s,a⟩)

theorem left_inverse (x : I → ℂ) : z.back (z.layer x) = x := by
  funext a
  obtain ⟨⟨s,i⟩,rfl⟩ := z.incoming.surjective a
  simp only [back_at, layer_at, Matrix.mulVec_mulVec, Tile.compressed_columns, Matrix.one_mulVec]

theorem right_inverse (x : O → ℂ) : z.layer (z.back x) = x := by
  funext a
  obtain ⟨⟨s,i⟩,rfl⟩ := z.outgoing.surjective a
  simp only [layer_at, back_at, Matrix.mulVec_mulVec, Tile.compressed_rows, Matrix.one_mulVec]

variable {E : Type*} [AddCommGroup E] [Module ℂ E]

/-- A layout of ordered words inside the common ambient register.
The first two equations locate the signed encodings at the incident
cuts. The last equation describes the operation on raw words without
referring to the exterior transform. -/
structure Placement (e : (I → ℂ) →ₗ[ℂ] E) (f : (O → ℂ) →ₗ[ℂ] E) (op : E →ₗ[ℂ] E) where
  finite : Fintype z.Sector
  enter : ∀ s, ((z.tile s).Words → ℂ) →ₗ[ℂ] E
  exit : ∀ s, ((z.tile s).Words → ℂ) →ₗ[ℂ] E
  before : ∀ x, e x = letI := finite
    ∑ s, enter s ((z.tile s).prepare *ᵥ fun i => x (z.incoming ⟨s,i⟩))
  after : ∀ y, f y = letI := finite
    ∑ s, exit s ((z.tile s).expand *ᵥ fun j => y (z.outgoing ⟨s,j⟩))
  action : ∀ s w, op (enter s w) = exit s ((z.tile s).ordered *ᵥ w)

theorem placed {e : (I → ℂ) →ₗ[ℂ] E} {f : (O → ℂ) →ₗ[ℂ] E} {op : E →ₗ[ℂ] E}
    (p : z.Placement e f op) (x : I → ℂ) : op (e x) = f (z.layer x) := by
  letI := p.finite
  rw [p.before, map_sum, p.after]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [p.action, Matrix.mulVec_mulVec, Tile.agreement, ← Matrix.mulVec_mulVec]
  simp only [layer_at]

end Split
end Fourier.RectangleSchedule
