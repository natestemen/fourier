import Fourier.CarrierSaved
import Fourier.ReadingProgram

/-!
# Coherent changes controlled by saved shapes

Each saved shape selects its own slab lengths and starting positions
on the same public list. The result is a signed state in each branch.
The inverse program runs at the output cut and empties the saved memory.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Young Strip Layout Carrier.Circuit

variable {n b : ℕ} {X Y : Type} (D : Action n X)

def dispatch {M : Type} (ops : M → (X → ℂ) →ₗ[ℂ] X → ℂ) :
    (M → X → ℂ) →ₗ[ℂ] M → X → ℂ where
  toFun v a := ops a (v a)
  map_add' v w := by funext a; exact map_add (ops a) _ _
  map_smul' c v := by funext a; exact map_smul (ops a) _ _

def start (e : Profile b) (ps : List (Tag b)) :
    Memory n → (X → ℂ) →ₗ[ℂ] X → ℂ
  | none => LinearMap.id
  | some a => send a.1 D (initialProfile b) e ps

def finish (e : Profile b) (ps : List (Tag b)) :
    Memory n → (X → ℂ) →ₗ[ℂ] X → ℂ
  | none => LinearMap.id
  | some a => back a.1 D (initialProfile b) e ps

def write (e : Profile b) (ps : List (Tag b)) : (X → ℂ) →ₗ[ℂ] Memory n → X → ℂ :=
  (dispatch (start D e ps)).comp (saved D (fun A => index A b))

def readBack (e : Profile b) (ps : List (Tag b)) :=
  (Carrier.Circuit.shift D (Carrier.save (fun A => index A b))).comp (dispatch (finish D e ps))

variable {D} {E : Action n Y} {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

theorem change_through (law : Law D) (h : Across D E L)
    (e : Profile b) (ps : List (Tag b)) (u : Memory n → X → ℂ) :
    dispatch (finish E e ps) (parallel _ L (dispatch (start D e ps) u)) =
      parallel _ L u := by
  funext a
  cases a with
  | none => rfl
  | some a => exact back_across _ law h _ _ _ _

theorem write_read (law : Law D) (h : Across D E L)
    (e : Profile b) (ps : List (Tag b)) (v : X → ℂ) :
    readBack E e ps (parallel _ L (write D e ps v)) = put none (L v) := by
  rw [write,readBack,LinearMap.comp_apply,LinearMap.comp_apply,change_through law h]
  exact h.save_restore law _ v

theorem write_blank (law : Law D) (e : Profile b) (ps : List (Tag b)) (v : X → ℂ) :
    write D e ps v none = 0 := saved_none _ _ _ law

theorem write_at (law : Law D) (e : Profile b) (ps : List (Tag b))
    (v : X → ℂ) (a : Index n) :
    write D e ps v (some a) =
      scale a.1 • send a.1 D (initialProfile b) e ps (orbit D v a.2 (index a.1 b)) := by
  change send a.1 D (initialProfile b) e ps
    (saved D (fun A => index A b) v (some a)) = _
  rw [saved_at _ _ _ law,map_smul]

theorem write_signed (law : Law D) (sch : Schedule b) (fit : n ≤ w b)
    (v : X → ℂ) (a : Index n) (s : Orientation) (j : Fin (t b))
    (r : Fin (count b)) (i : ℕ) (g : GroupN (length s (tile a.1 (j,r)).val i)) :
    let z := write D (fun _ => s) (bandTags j) v (some a)
    localAction a.1 D (j,r) ((run s (tile a.1 (j,r)) i).embed g) z =
      (s.character g : ℂ) • z := by
  dsimp only
  rw [write_at law,LinearEquiv.map_smul,
    send_character a.1 sch fit (orbit_copy D v law a.2),smul_comm]

end Fourier.Contents.Reading
