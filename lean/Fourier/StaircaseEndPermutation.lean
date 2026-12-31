import Fourier.StaircaseEndSlots

/-!
# Permuting the tagged control while preserving all output letters

A public/addressed scan is conjugated by two wire permutations. Only
the relabeling at the ends of the whole pass depends on the exterior
lengths. It is paid once per meeting.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open Sweep Strip CliffordT Equiv

variable {m n b N p t q : ℕ} {g h : Geometry} {a : Frontier} {cs : List Cell}

def join (π : Perm (Fin m)) (τ : Perm (Fin n)) : Perm (Fin (m+n)) :=
  finSumFinEquiv.symm.trans ((sumCongr π τ).trans finSumFinEquiv)

theorem join_read (π : Perm (Fin m)) (τ : Perm (Fin n)) (x : Bits m) (y : Bits n) :
    Fin.append x y ∘ join π τ = Fin.append (x ∘ π) (y ∘ τ) := by
  funext i
  cases i using Fin.addCases <;> simp [join]

def bankMap (n : ℕ) (π : Perm (Fin m)) : Perm (Fin (m*n)) :=
  finProdFinEquiv.symm.trans ((prodCongr π (Equiv.refl _)).trans finProdFinEquiv)

theorem bank_read (π : Perm (Fin m)) (x : Fin m → Bits n) :
    Binary.fields x ∘ bankMap n π = Binary.fields (x ∘ π) := by
  funext i
  obtain ⟨⟨l,r⟩,rfl⟩ := finProdFinEquiv.surjective i
  simp [bankMap,Binary.field_at]

theorem perm_exists (le : g.capacity ≤ h.capacity) (small : Store.count g a ≤ 2*b)
    (room : Store.count h a ≤ 2*b) :
    ∃ π : Perm (Fin (storeSize b)), ∀ x : g.Cut a cs,
      Store.code b (bitReserve b) x ∘ π = code h b x := by
  obtain ⟨π,ok⟩ := reorder (cs := cs) le small room
  refine ⟨join (Equiv.refl (Fin (bitReserve b))) (bankMap (LocalRows.width b) π),fun x => ?_⟩
  change Fin.append _ (Binary.fields (Binary.pair b ∘ payload g x)) ∘ join _ _ =
    Fin.append _ (Binary.fields (Binary.pair b ∘ payload h x))
  rw [join_read,bank_read]
  have eq : (Binary.pair b ∘ payload g x) ∘ π = Binary.pair b ∘ payload h x := by
    funext i
    simp only [Function.comp_apply,ok]
  rw [eq]
  rfl

def perm (le : g.capacity ≤ h.capacity) (small : Store.count g a ≤ 2*b)
    (room : Store.count h a ≤ 2*b) (cs : List Cell) : Perm (Fin (storeSize b)) :=
  (perm_exists (cs := cs) le small room).choose

theorem perm_code (le : g.capacity ≤ h.capacity) (small : Store.count g a ≤ 2*b)
    (room : Store.count h a ≤ 2*b) (x : g.Cut a cs) :
    Store.code b (bitReserve b) x ∘ perm le small room cs = code h b x :=
  (perm_exists (cs := cs) le small room).choose_spec x

def rename (F : Wire.Field m n) (π : Perm (Fin m)) : Wire.Field m n where
  code x := F.code (x ∘ π)
  loc := π.symm.toEmbedding.trans F.loc
  atLoc x i := by simp [F.atLoc]
  elsewhere x u miss := by
    apply F.elsewhere
    rintro ⟨j,rfl⟩
    exact miss ⟨π j,by simp⟩

theorem rename_cost (F : Wire.Field m n) (π : Perm (Fin m)) :
    (rename F π).cost = F.cost := rfl

def shuffle (N p t b : ℕ) (π : Perm (Fin q)) : Word N p t b q :=
  let F := Format.fixed N p t b q
  F.word (rename F (join (Equiv.refl _) π))

theorem shuffle_cost (π : Perm (Fin q)) :
    (shuffle N p t b π).length ≤ 3*Format.tapeWidth N p t b q := by
  unfold shuffle
  apply (Wire.Field.length _ _).trans
  rw [rename_cost,Format.fixed_cost,zero_add,add_zero]

theorem shuffle_at (π : Perm (Fin q)) (tag : Bits q) (w : page N p t b) :
    eval (shuffle N p t b π) (neutral tag w) = neutral (tag ∘ π) w := by
  rw [← Format.fixed_at,← Format.fixed_at,shuffle,Wire.Field.acts]
  simp only [rename,Peel.Tape.header,join_read]
  rfl

theorem unshuffle_at (π : Perm (Fin q)) (tag : Bits q) (w : page N p t b) :
    (eval (shuffle N p t b π)).symm (neutral (tag ∘ π) w) = neutral tag w := by
  rw [← shuffle_at,LinearIsometryEquiv.symm_apply_apply]

end Fourier.Staircase.Profile.EdgeScan.Reserve
