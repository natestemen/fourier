import Fourier.OpenMatchCircuit
import Fourier.PrimarySlotsTest

/-!
# From a star insertion to actual permutation coordinates

Each run has a permutation with its length attached. A position is an
inverse permutation entry. The previous old entries keep their names,
and a new star has the last name. Pending entries of earlier runs
keep their previous images.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Young UnitGrid Strip DiagramWindow InputStrip
variable {m n k h M t : ℕ}

structure Lane where
  n : ℕ
  order : GroupN n

namespace Lane

def pos (u : Lane) := image u.order⁻¹

def amp (u : Lane) (d : Orientation) : ℂ := (d.character u.order : ℂ) / Law.root u.n

theorem lt (u : Lane) (ht : t < u.n) : u.pos t < u.n := image_lt _ ht

def ofSize (u : Lane) (e : u.n = k) : GroupN k := e ▸ u.order

theorem pack (u : Lane) (e : u.n = k) : (⟨k,u.ofSize e⟩ : Lane) = u := by
  subst k
  rfl

def add (u : Lane) (e : u.n = k) (v : Placement k h) : Lane :=
  ⟨h,v.perm (u.ofSize e)⟩

theorem add_amp (u : Lane) (e : u.n = k) (v : Placement k h) (d : Orientation) :
    (u.add e v).amp d = (v.weight d : ℂ) * u.amp d := by
  subst k
  exact Shuffle.star_step d v _

theorem earlier (start : m ≤ n) (len : M = m+k) (p : GroupN n) (v : Placement k h)
    (a : ℕ) (ha : a < n-m) :
    image (Placement.run start len p v) (M+a) = image p (m+a) := by
  let i : Fin n := ⟨m+a,by omega⟩
  have fits := Placement.fits start len v
  let b : Fin (n+h) := ⟨M+a,by cases v <;> omega⟩
  have l : (v.flow start len).r 0 = m := by simp [Placement.flow]
  have e := (v.flow start len).perm_suffix p i (by rw [l];unfold i;dsimp;omega)
    h le_rfl b (by rw [(v.flow start len).finish,l];simp [b,i];omega)
  exact (image_at _ b).trans ((congrArg Fin.val e).trans (image_at p i).symm)

theorem old (start : m ≤ n) (len : M = m+k) (p : GroupN n)
    (u : Lane) (e : u.n = k) (v : Placement k h) (a : ℕ) (ha : a < k) :
    image (Placement.run start len p v) (m+u.pos a) = n + (u.add e v).pos a := by
  subst k
  let i : Fin u.n := ⟨a,ha⟩
  have fits := Placement.fits start len v
  let b : Fin (n+h) := ⟨m+u.pos a,by have := u.lt ha;omega⟩
  have t : u.pos a = (u.order⁻¹ i).val := image_at _ i
  have r : (u.add rfl v).pos a = (v.slot (u.order⁻¹ i)).val := by
    cases v with
    | plain => exact t
    | star j =>
      change image (StarShuffle.shuffle j u.order)⁻¹ i.castSucc.val = _
      rw [image_at]
      apply congrArg Fin.val
      apply (StarShuffle.shuffle j u.order).injective
      simp
      change i.castSucc = StarShuffle.shuffle j u.order (j.succAbove (u.order⁻¹ i))
      simp
  rw [r]
  exact (image_at _ b).trans (congrArg Fin.val
    (Placement.old_image start len p v (u.order⁻¹ i) b (congrArg (m+·) t)))

theorem born (start : m ≤ n) (len : M = m+k) (p : GroupN n)
    (u : Lane) (e : u.n = k) (v : Placement k h) (hit : k < h) :
    image (Placement.run start len p v) (M+(n-m)) = n + (u.add e v).pos k := by
  cases v with
  | plain => omega
  | star t =>
    have r : (u.add e (.star t)).pos k = t.val := by
      change image (StarShuffle.shuffle t (u.ofSize e))⁻¹ (Fin.last k).val = t.val
      rw [image_at]
      apply congrArg Fin.val
      apply (StarShuffle.shuffle t (u.ofSize e)).injective
      simp
    rw [r]
    let d := (Placement.star t).flow start len
    have now : d.r (t.val+1) = d.r t.val := by simp [d,Placement.flow,Placement.count]
    have t0 : d.r t.val = m+t.val := by
      simp only [d,Placement.flow,Placement.count,lt_self_iff_false,ite_false,Nat.sub_zero]
      rw [min_eq_right (Nat.le_of_lt_succ t.isLt)]
    let i : Fin (n+(k+1)) := ⟨M+(n-m),by omega⟩
    exact (image_at _ i).trans (congrArg Fin.val
      (d.perm_star p le_rfl t now i (by rw [d.finish,t0];dsimp [i];omega)))

end Lane
end Fourier.RectangleSchedule.Geometry
