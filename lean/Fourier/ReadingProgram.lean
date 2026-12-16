import Fourier.ReadingChange
import Fourier.CarrierNatural
import Fourier.FrameOrder

/-!
# Changing all the slabs in a public band

A list of physical subgroup extractions, seed permutations and inverse
extractions acts in order on one chunk. Its inverse at a later cut
cancels it across a transported chunk action. A repeated or empty slot
still has its specified place in the recursive call list.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Strip Young Layout Carrier.Circuit
variable {n b : ℕ} {X Y : Type} (A : Shape n)

abbrev Profile (b : ℕ) := Tag b → Orientation

def initialProfile (b : ℕ) : Profile b := fun p => direction (w b) p.1

def indices (d : Profile b) : Registers A b := fun p => seed (d p) (tile A p)

def setAt (d e : Profile b) (p : Tag b) : Profile b := Function.update d p (e p)

def finalProfile (d e : Profile b) (ps : List (Tag b)) : Profile b :=
  fun p => if p ∈ ps then e p else d p

theorem final_cons (d e : Profile b) (p : Tag b) (ps : List (Tag b)) :
    finalProfile d e (p::ps) = finalProfile (setAt d e p) e ps := by
  funext q
  by_cases h : q = p
  · subst q; simp [finalProfile,setAt]
  simp [finalProfile,setAt,h]

theorem indices_set (d e : Profile b) (p : Tag b) :
    indices A (setAt d e p) = Function.update (indices A d) p (seed (e p) (tile A p)) := by
  funext q
  by_cases h : q = p
  · subst q; simp [indices,setAt]
  simp [indices,setAt,h]

def rotate (D : Action n X) (d e : Profile b) (p : Tag b) :=
  swapIndex (localAction A D p) (turn _ (d p) (e p))

def reset (D : Action n X) (d e : Profile b) (p : Tag b) :=
  swapIndex (localAction A D p) (Carrier.Circuit.reverse (turn _ (d p) (e p)))

def send (D : Action n X) (d e : Profile b) : List (Tag b) → (X → ℂ) →ₗ[ℂ] X → ℂ
  | [] => LinearMap.id
  | p::ps => (send D (setAt d e p) e ps).comp (rotate A D d e p)

def back (D : Action n X) (d e : Profile b) : List (Tag b) → (X → ℂ) →ₗ[ℂ] X → ℂ
  | [] => LinearMap.id
  | p::ps => (reset A D d e p).comp (back D (setAt d e p) e ps)

variable {D : Action n X} {J : Tableau A → X → ℂ}
    {E : Action n Y} {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

theorem local_law (law : Law D) (p : Tag b) : Law (localAction A D p) :=
  law.restrict (carrier A b p.1 p.2).embed

theorem reset_across (law : Law D) (c : Across D E L)
    (d e : Profile b) (p : Tag b) (v : X → ℂ) :
    reset A E d e p (L (rotate A D d e p v)) = L v := by
  have hc : Across (localAction A D p) (localAction A E p) L :=
    c.restrict (carrier A b p.1 p.2).embed
  rw [reset,rotate,hc.swap_eq (local_law A law p),unswap (local_law A law p)]

theorem back_across (law : Law D) (c : Across D E L)
    (d e : Profile b) (ps : List (Tag b)) (v : X → ℂ) :
    back A E d e ps (L (send A D d e ps v)) = L v := by
  induction ps generalizing d v with
  | nil => rfl
  | cons p ps ih =>
    rw [back,send,LinearMap.comp_apply,LinearMap.comp_apply,ih,reset_across A law c]

variable (sch : Schedule b) (fit : n ≤ w b)
include sch fit

theorem rotate_copy (h : Intertwines D J) (d e : Profile b) (p : Tag b) :
    rotate A D d e p (J (assemble A (indices A d))) =
      J (assemble A (indices A (setAt d e p))) := by
  rw [indices_set]
  have eq := turn_slab A sch fit h (indices A d) p (d p) (e p) rfl
  change release _ (change (localAction A D p) (turn _ (d p) (e p)) (uniform _ (put () (J (assemble A (indices A d)))))) () = _
  rw [eq,release_uniform,put,if_pos rfl]

theorem send_copy (h : Intertwines D J) (d e : Profile b) (ps : List (Tag b)) :
    send A D d e ps (J (assemble A (indices A d))) =
      J (assemble A (indices A (finalProfile d e ps))) := by
  induction ps generalizing d with
  | nil =>
    have eq : finalProfile d e [] = d := by funext p; simp [finalProfile]
    rw [eq]; rfl
  | cons p ps ih =>
    rw [send,LinearMap.comp_apply,rotate_copy A sch fit h,ih,final_cons]

theorem send_index (h : Intertwines D J) (e : Profile b) (ps : List (Tag b)) :
    send A D (initialProfile b) e ps (J (index A b)) =
      J (assemble A (indices A (finalProfile (initialProfile b) e ps))) := by
  rw [← assemble_default A sch fit]
  exact send_copy A sch fit h (initialProfile b) e ps

def bandTags (j : Fin (t b)) : List (Tag b) :=
  List.ofFn (fun a : Fin (count b) => (j,a))

omit sch fit in
theorem member (j : Fin (t b)) (a : Fin (count b)) : (j,a) ∈ bandTags j := by
  simp [bandTags]

theorem send_character (h : Intertwines D J) (s : Orientation)
    (j : Fin (t b)) (a : Fin (count b)) (i : ℕ)
    (g : GroupN (length s (tile A (j,a)).val i)) :
    let v := send A D (initialProfile b) (fun _ => s) (bandTags j) (J (index A b))
    localAction A D (j,a) ((run s (tile A (j,a)) i).embed g) v =
      (s.character g : ℂ) • v := by
  dsimp only
  rw [send_index A sch fit h]
  apply slab_character A sch fit h _ (j,a) s _ i g
  simp only [indices,finalProfile,if_pos (member j a)]

end Fourier.Contents.Reading
