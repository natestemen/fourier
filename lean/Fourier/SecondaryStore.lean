import Fourier.SecondaryChunks

/-!
# Clean secondary action, including all chunk indices

Save each chunk into its own register, apply the grouped exchange
on every fully saved branch using the actual shapes, and restore
at the destination. Malformed memories have zero amplitude on a
saved input. No shape or index is left in the auxiliary registers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Chunks
open Young Young.Cut Young.Cut.Panel Contents Contents.Reading.Bank Carrier.Circuit

variable {N j v s : ℕ} {P : Plan N} {X : Type}

abbrev File (P : Plan N) (v j : ℕ) := MemoryFile (amount (j := j) P v)

def Full (m : File P v j) := ∀ i, ∃ r, m i = some r

def savedShapes (m : File P v j) (h : Full m) : Shapes P v j :=
  fun d c => (h (d,c)).choose.1

def branch (D : Action N X) (s : ℕ) (m : File P v j) (z : X → ℂ) :=
  if h : Full m then panel D (savedShapes m h) s z else z

def circuit (D : Action N X) (P : Plan N) (v s j : ℕ) (z : X → ℂ) : File P v j → X → ℂ :=
  let mem := store 0 (family P v D false) (keys j) z
  clear 0 (family P v D true) (keys j) (fun m => branch D s m (mem m))

variable {D : Action N X}

theorem saved_full (law : Law D) (m : File P v j) (z : X → ℂ)
    (nz : store 0 (family P v D false) (keys j) z m ≠ 0) : Full m := by
  intro i
  have h := store_prepared 0 (laws P v law false) (independent P v law)
    (keys j) (unique j) z m i (member i)
  cases e : m i with
  | none => rw [e] at h;exact (nz h).elim
  | some r => exact ⟨r,rfl⟩

theorem clean (law : Law D) (stop : v < 2^s) (x : P.x ≤ v*j) (y : P.y ≤ v*j) (z : X → ℂ) :
    circuit D P v s j z = put (blank _) (D P.perm z) := by
  unfold circuit
  let mem := store 0 (family P v D false) (keys j) z
  have eq : (fun m => branch D s m (mem m)) = parallel _ (D P.perm).toLinearMap mem := by
    funext m
    change branch D s m (mem m) = D P.perm (mem m)
    rw [branch]
    split
    next h => exact panel_exact _ _ law (covers _ stop x y) _
    next h =>
      have e : mem m = 0 := of_not_not (fun nz => h (saved_full law m z nz))
      rw [e,map_zero]
  dsimp only
  rw [eq]
  exact Contents.Reading.Bank.clean 0 (laws P v law false) (laws P v law true)
    (across P v law) (keys j) z

def onLabel (N : ℕ) : Action N (Label N) := fun g =>
  { toFun := left g
    invFun := left g⁻¹
    left_inv := fun z => by rw [← left_mul,inv_mul_cancel,left_one]
    right_inv := fun z => by rw [← left_mul,mul_inv_cancel,left_one]
    map_add' := fun z u => by
      funext i
      simp [left,mul_add,Finset.sum_add_distrib]
    map_smul' := fun a z => by
      funext i
      simp [left,Finset.mul_sum,mul_left_comm a] }

theorem onLabel_law (N : ℕ) : Law (onLabel N) :=
  ⟨left_one,fun g f z => (left_mul g f z).symm⟩

theorem label_clean {b : ℕ} (sch : Layout.Schedule b) (x : P.x ≤ Layout.w b)
    (y : P.y ≤ Layout.w b) (z : Label N → ℂ) :
    circuit (onLabel N) P (Layout.u b) (Layout.t b) (Layout.J (Layout.t b)) z =
      put (blank _) (left P.perm z) :=
  clean (onLabel_law N) (Secondary.stop sch) (x.trans sch.cover) (y.trans sch.cover) _

end Fourier.Secondary.Chunks
