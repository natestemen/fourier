import Fourier.ReadingSaved

/-!
# Simultaneous sign constraints

Saving a second chunk and changing its slabs preserves every eigenvector
condition for a commuting action. This includes arbitrary amplitudes
in the first saved index. On return, both saved registers are blank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading
open Young Strip Layout Carrier.Circuit
variable {n k b : ℕ} {X Y : Type} {D : Action n X} {E : Action n Y}
    {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

theorem rotate_across (A : Shape n) (law : Law D) (c : Across D E L)
    (d e : Profile b) (p : Tag b) (v : X → ℂ) :
    rotate A E d e p (L v) = L (rotate A D d e p v) :=
  (c.restrict (carrier A b p.1 p.2).embed).swap_eq (local_law A law p) _ _

theorem send_across (A : Shape n) (law : Law D) (c : Across D E L)
    (d e : Profile b) (ps : List (Tag b)) (v : X → ℂ) :
    send A E d e ps (L v) = L (send A D d e ps v) := by
  induction ps generalizing d v with
  | nil => rfl
  | cons p ps ih =>
    rw [send,send,LinearMap.comp_apply,LinearMap.comp_apply,rotate_across A law c,ih]

theorem saved_across (law : Law D) (c : Across D E L)
    (s : (A : Shape n) → Tableau A) (v : X → ℂ) (a : Memory n) :
    saved E s (L v) a = L (saved D s v a) := by
  have eq := c.shift_eq law (Carrier.save s) (put none v)
  rw [parallel_put] at eq
  exact congrFun eq a

theorem write_across (law : Law D) (c : Across D E L)
    (e : Profile b) (ps : List (Tag b)) (v : X → ℂ) (a : Memory n) :
    write E e ps (L v) a = L (write D e ps v a) := by
  change start E e ps a (saved E (fun A => index A b) (L v) a) =
    L (start D e ps a (saved D (fun A => index A b) v a))
  rw [saved_across law c]
  cases a with
  | none => rfl
  | some a => exact send_across a.1 law c _ _ _ _

theorem write_preserves (law : Law D) (T : (X → ℂ) →ₗ[ℂ] X → ℂ) (c : Across D D T)
    {v : X → ℂ} {zeta : ℂ} (ev : T v = zeta • v)
    (e : Profile b) (ps : List (Tag b)) (a : Memory n) :
    T (write D e ps v a) = zeta • write D e ps v a := by
  rw [← write_across law c,ev,map_smul,Pi.smul_apply]

def both (D : Action n X) (F : Action k X) (d e : Profile b)
    (ps qs : List (Tag b)) (v : X → ℂ) (a : Memory n) :=
  write F e qs (write D d ps v a)

variable {F : Action k X} {G : Action k Y}

theorem both_read (hD : Law D) (hF : Law F) (c : Across D E L) (r : Across F G L)
    (d e : Profile b) (ps qs : List (Tag b)) (v : X → ℂ) :
    readBack E d ps (fun a =>
      readBack G e qs (parallel _ L (both D F d e ps qs v a)) none) = put none (L v) := by
  simp only [both,write_read hF r,put,↓reduceIte]
  exact write_read hD c d ps v

theorem both_clean (hD : Law D) (hF : Law F) (c : Across D E L) (r : Across F G L)
    (d e : Profile b) (ps qs : List (Tag b)) (v : X → ℂ) (a : Memory k) :
    readBack E d ps (fun m =>
      readBack G e qs (parallel _ L (both D F d e ps qs v m)) a) =
        if a = none then put none (L v) else 0 := by
  cases a with
  | none => rw [if_pos rfl]; exact both_read hD hF c r d e ps qs v
  | some a =>
    simp only [both,write_read hF r,put,reduceCtorEq,↓reduceIte]
    exact map_zero _

def Signed (D : Action n X) (A : Shape n) (s : Orientation) (j : Fin (t b))
    (z : X → ℂ) : Prop :=
  ∀ (r : Fin (count b)) (i : ℕ) (g : GroupN (length s (tile A (j,r)).val i)),
    localAction A D (j,r) ((run s (tile A (j,r)) i).embed g) z =
      (s.character g : ℂ) • z

theorem both_signed (hD : Law D) (hF : Law F) (comm : ∀ p q v, F q (D p v) = D p (F q v))
    (sch : Schedule b) (fn : n ≤ w b) (fk : k ≤ w b)
    (s t' : Orientation) (j l : Fin (t b)) (v : X → ℂ) (a : Index n) (c : Index k) :
    let z := both D F (fun _ => s) (fun _ => t') (bandTags j) (bandTags l)
      v (some a) (some c)
    Signed D a.1 s j z ∧ Signed F c.1 t' l z := by
  refine ⟨?_,fun r i g => write_signed hF sch fk _ c t' l r i g⟩
  intro r i g
  exact write_preserves hF (D _).toLinearMap (comm _)
    (write_signed hD sch fn v a s j r i g) _ _ _

end Fourier.Contents.Reading
